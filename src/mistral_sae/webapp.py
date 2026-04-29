"""
@author Concordance / Rémy SIAHAAN
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from transformers import Mistral3ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
from typing_extensions import Any

from mistral_sae.common import Device, parse_dtype
from mistral_sae.config import CONFIG
from mistral_sae.logging import logger
from mistral_sae.sae import SAE, load_sae_checkpoint

MAX_INPUT_CHARS = 4000
MAX_HISTORY_MESSAGES = 30
BUSY_MODE_REJECT = True
MOCK_STREAM_DELAY_SECONDS = 0.03


def _flatten_ids(value: Any) -> list[int]:
    ids = value.tolist()
    if not ids:
        return []
    if isinstance(ids[0], list):
        return ids[0]
    return ids


class FullTextWithoutPromptStreamer:
    def __init__(self, tokenizer: MistralTokenizer, prompt_text: str):
        self.tokenizer = tokenizer
        self.prompt_text = prompt_text
        self.all_ids: list[int] = []
        self.last_text = ""
        self.q: queue.Queue[Any] = queue.Queue()
        self._end = object()
        self.special_ids: set[int] = set()

        try:
            tok = tokenizer.instruct_tokenizer.tokenizer
            for attr in ("eos_id", "bos_id", "pad_id"):
                if hasattr(tok, attr):
                    self.special_ids.add(int(getattr(tok, attr)))
        except Exception:  # noqa: BLE001
            pass

    def put(self, value: Any) -> None:
        new_ids = [tid for tid in _flatten_ids(value) if tid not in self.special_ids]
        if not new_ids:
            return
        self.all_ids.extend(new_ids)
        try:
            text = self.tokenizer.decode(self.all_ids)
        except Exception:  # noqa: BLE001
            return
        if self.prompt_text and text.startswith(self.prompt_text):
            text = text[len(self.prompt_text):]
        text = text.lstrip("\n")
        if text != self.last_text:
            self.last_text = text
            self.q.put(text)

    def end(self) -> None:
        self.q.put(self._end)


class CancelOnEvent(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):  # noqa: ANN001
        return self.event.is_set()


def _feature_activation_from_sparse_output(sparse_output, feature_idx: int, n_tokens: int) -> torch.Tensor:
    coo = sparse_output.to_coo()
    values = torch.zeros((n_tokens,), device=coo.act.device, dtype=torch.float32)
    mask = coo.idxH == int(feature_idx)
    if torch.any(mask):
        values.index_add_(0, coo.idxB[mask], coo.act[mask].to(torch.float32))
    return values


def _get_attr_path(root: Any, path: tuple[str, ...]) -> Any | None:
    obj = root
    for attr in path:
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)
    return obj


def _resolve_hook_layer(model: Any, layer_idx: int):
    candidate_paths = (
        ("model", "language_model", "layers"),  # HF Mistral3ForConditionalGeneration
        ("model", "layers"),  # text-only wrappers exposing layers directly
        ("language_model", "layers"),  # intermediate wrappers
        ("layers",),  # raw decoder model
        ("model", "llm", "layers"),  # legacy path
        )
    for path in candidate_paths:
        layers = _get_attr_path(model, path)
        if layers is None:
            continue
        try:
            size = len(layers)
        except Exception:  # noqa: BLE001
            continue
        if layer_idx < 0 or layer_idx >= size:
            raise IndexError(f"sae_layer={layer_idx} out of range for layers size={size} (path={'.'.join(path)}).")
        return layers[layer_idx]
    checked = ", ".join(".".join(p) for p in candidate_paths)
    raise AttributeError(
            f"Could not resolve transformer layers on model type {type(model).__name__}. Checked paths: {checked}."
            )


def make_feature_clamp_hook(
        sae: SAE,
        feature_idx: int,
        clamp_value: float,
        *,
        apply_all_tokens: bool = True,
        ):
    wd_row = sae.decoder_weight_as_encoder_layout[feature_idx, :].detach().to(torch.float32)

    def hook(_module, _inputs, output):  # noqa: ANN001
        is_tuple = isinstance(output, tuple)
        x = output[0] if is_tuple else output
        bsz, seq_len, dim = x.shape
        if not apply_all_tokens:
            x_work = x[:, -1:, :]
        else:
            x_work = x
        x_flat = x_work.reshape(-1, dim).to(torch.float32)

        with torch.no_grad():
            encoder_input = x_flat.to(device=sae.encoder_weight.device, dtype=sae.encoder_weight.dtype)
            sparse_output = sae.encoder(encoder_input)
            fk = _feature_activation_from_sparse_output(sparse_output, feature_idx=feature_idx,
                                                        n_tokens=x_flat.shape[0])
            delta = (float(clamp_value) - fk).unsqueeze(1) * wd_row.unsqueeze(0)
            x_mod_flat = x_flat + delta

        if not apply_all_tokens:
            x_mod = x.clone()
            x_mod[:, -1:, :] = x_mod_flat.to(x.dtype).reshape(bsz, 1, dim)
        else:
            x_mod = x_mod_flat.to(x.dtype).reshape(bsz, seq_len, dim)
        if is_tuple:
            return (x_mod,) + output[1:]
        return x_mod

    return hook


def _build_mock_reply(*, prompt: str, u: float, apply_all_tokens: bool, feature_id: int) -> str:
    now = datetime.now().strftime("%H:%M:%S")
    mode = "all tokens" if apply_all_tokens else "last token only"
    strength = abs(float(u))
    trend = "strong" if strength >= 7 else "medium" if strength >= 3 else "subtle"
    direction = "positive" if u >= 0 else "negative"
    preview = prompt.strip().replace("\n", " ")
    preview = preview[:140] + ("..." if len(preview) > 140 else "")

    return (
        f"### Mock Response ({now})\n\n"
        f"This is a **mock inference** output.\n\n"
        f"- Feature: `{feature_id}`\n"
        f"- Steering mode: `{mode}`\n"
        f"- Steering value `u`: `{u:.2f}` ({direction}, {trend})\n\n"
        f"Prompt preview:\n"
        f"`{preview}`"
    )


def _chunk_progressive(text: str, *, min_chars: int = 12, max_chars: int = 44) -> list[str]:
    chunks: list[str] = []
    cursor = 0
    step = min_chars
    while cursor < len(text):
        next_cursor = min(len(text), cursor + step)
        chunks.append(text[:next_cursor])
        cursor = next_cursor
        step = min(max_chars, step + 4)
    return chunks


@dataclass
class RuntimeState:
    checkpoint_path: Path | None
    mockup: bool = False
    loaded: bool = False
    tokenizer: MistralTokenizer | None = None
    model: Mistral3ForConditionalGeneration | None = None
    sae: SAE | None = None
    gen_lock: threading.Lock = field(default_factory=threading.Lock)
    load_lock: threading.Lock = field(default_factory=threading.Lock)

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self.load_lock:
            if self.loaded:
                return
            if self.mockup:
                self.loaded = True
                logger.info("Web app runtime loaded in mockup mode (no model or SAE checkpoint).")
                return
            model_id = CONFIG.llm.model_id
            device: Device = CONFIG.llm.device
            model_dtype = parse_dtype(CONFIG.llm.dtype)
            if self.checkpoint_path is None:
                raise ValueError("Checkpoint path is required when mockup mode is disabled.")

            logger.info("Web app runtime loading started: model_id=%s, checkpoint=%s", model_id, self.checkpoint_path)
            tokenizer = MistralTokenizer.from_hf_hub(model_id)
            model = Mistral3ForConditionalGeneration.from_pretrained(model_id, torch_dtype=model_dtype)
            model.to(device)
            model.eval()
            if self.checkpoint_path.suffix == ".pt":
                payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                weights = payload.get("weights")
                if not isinstance(weights, dict):
                    raise ValueError(f"Checkpoint {self.checkpoint_path} is not a valid SAE checkpoint.")
                encoder_weight = weights.get("encoder_weight")
                if encoder_weight is None:
                    raise ValueError("Checkpoint is missing weights.encoder_weight.")
                latent_dim, d_in = int(encoder_weight.shape[0]), int(encoder_weight.shape[1])

                sae = SAE(
                        dimension=d_in,
                        latent_dimension=latent_dim,
                        encoder_type=CONFIG.sae.encoder_type,
                        encoder_implementation=CONFIG.sae.encoder_implementation,
                        decoder_implementation=CONFIG.sae.decoder_implementation,
                        topk=CONFIG.sae.topk,
                        topk_aux=CONFIG.sae.topk_aux,
                        topk_apply_relu=CONFIG.sae.topk_apply_relu,
                        tied_init=CONFIG.sae.tied_init,
                        device=device,
                        dtype=parse_dtype(CONFIG.mixed_precision.master_weights_dtype),
                        )
                load_sae_checkpoint(
                        self.checkpoint_path,
                        sae=sae,
                        optimizer=None,
                        load_optimizer_state=False,
                        strict_shapes=bool(CONFIG.sae.checkpoint_strict_shapes),
                        map_location=device,
                        )
                sae.eval()
            else:
                sae_source = self.checkpoint_path
                if sae_source.is_file() and sae_source.suffix == ".safetensors":
                    sae_source = sae_source.parent
                if not sae_source.exists():
                    raise ValueError(f"SAE source path not found: {sae_source}")
                sae = SAE.from_pretrained(str(sae_source))
                sae = sae.to(device=device, dtype=parse_dtype(CONFIG.mixed_precision.master_weights_dtype))
                sae.eval()

            self.tokenizer = tokenizer
            self.model = model
            self.sae = sae
            self.loaded = True
            logger.info("Web app runtime loaded.")


def create_app(*, checkpoint_path: str | Path | None = None, mockup: bool = False) -> FastAPI:
    resolved_checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    state = RuntimeState(checkpoint_path=resolved_checkpoint, mockup=bool(mockup))
    app = FastAPI()

    static_dir = Path(__file__).resolve().parents[2] / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def home():
        index_file = static_dir / "index.html"
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.websocket("/ws")
    async def ws_chat(ws: WebSocket):
        await ws.accept()
        await ws.send_text(
                json.dumps(
                        {
                            "type"              : "meta",
                            "mockup"            : bool(state.mockup),
                            "default_feature_id": int(CONFIG.app.default_feature_id),
                            "max_new_tokens"    : int(CONFIG.app.max_new_tokens),
                            }
                        )
                )
        history = []
        in_flight = False

        try:
            while True:
                payload = json.loads(await ws.receive_text())
                text = (payload.get("text") or "").strip()
                if not text:
                    await ws.send_text(json.dumps({"type": "error", "message": "Empty message."}))
                    continue
                if len(text) > MAX_INPUT_CHARS:
                    await ws.send_text(
                            json.dumps({"type": "error", "message": f"Message too long (max {MAX_INPUT_CHARS} chars)."})
                            )
                    continue
                if in_flight:
                    await ws.send_text(json.dumps({"type": "error", "message": "Generation already in progress."}))
                    continue

                if BUSY_MODE_REJECT and state.gen_lock.locked():
                    await ws.send_text(json.dumps({"type": "error", "message": "Server busy. Try again."}))
                    continue

                u = float(payload.get("u", 5.0))
                u = max(-10.0, min(10.0, u))
                clamp_value = float(CONFIG.app.clamp_scale) * u
                apply_all_tokens = bool(payload.get("apply_all_tokens", True))
                feature_id = int(payload.get("feature_id", CONFIG.app.default_feature_id))
                if feature_id < 0:
                    await ws.send_text(json.dumps({"type": "error", "message": "feature_id must be >= 0."}))
                    continue

                history.append({"role": "user", "content": [{"type": "text", "text": text}]})
                if len(history) > MAX_HISTORY_MESSAGES:
                    history = history[-MAX_HISTORY_MESSAGES:]

                if state.mockup:
                    in_flight = True
                    mock_reply = _build_mock_reply(
                            prompt=text,
                            u=u,
                            apply_all_tokens=apply_all_tokens,
                            feature_id=feature_id,
                            )
                    try:
                        for partial in _chunk_progressive(mock_reply):
                            await ws.send_text(json.dumps({"type": "set", "text": partial}))
                            await asyncio.sleep(MOCK_STREAM_DELAY_SECONDS)
                        await ws.send_text(json.dumps({"type": "done"}))
                    except WebSocketDisconnect:
                        raise
                    finally:
                        history.append({"role": "assistant", "content": mock_reply})
                        if len(history) > MAX_HISTORY_MESSAGES:
                            history = history[-MAX_HISTORY_MESSAGES:]
                        in_flight = False
                    continue

                state.ensure_loaded()
                assert state.model is not None and state.tokenizer is not None and state.sae is not None
                if feature_id >= int(state.sae.latent_dimension):
                    await ws.send_text(
                            json.dumps(
                                    {
                                        "type"   : "error",
                                        "message": (
                                            f"feature_id {feature_id} is out of range for SAE latent dimension "
                                            f"{int(state.sae.latent_dimension)}."
                                        ),
                                        }
                                    )
                            )
                    continue

                tokenized = state.tokenizer.encode_chat_completion(ChatCompletionRequest(messages=history))
                prompt_ids = tokenized.tokens
                prompt_text = state.tokenizer.decode(prompt_ids)
                streamer = FullTextWithoutPromptStreamer(state.tokenizer, prompt_text)
                stop_event = threading.Event()
                in_flight = True

                def _run_job() -> None:
                    with state.gen_lock:
                        layer_module = _resolve_hook_layer(state.model, int(CONFIG.llm.sae_layer))
                        hook_handle = layer_module.register_forward_hook(
                                make_feature_clamp_hook(
                                        state.sae,
                                        feature_id,
                                        clamp_value,
                                        apply_all_tokens=apply_all_tokens,
                                        )
                                )
                        try:
                            input_ids = torch.tensor([prompt_ids], device=CONFIG.llm.device)
                            attention_mask = torch.ones_like(input_ids, device=CONFIG.llm.device)
                            with torch.no_grad():
                                state.model.generate(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        max_new_tokens=int(CONFIG.app.max_new_tokens),
                                        do_sample=True,
                                        temperature=0.8,
                                        top_p=0.95,
                                        streamer=streamer,
                                        stopping_criteria=StoppingCriteriaList([CancelOnEvent(stop_event)]),
                                        )
                        finally:
                            hook_handle.remove()
                            streamer.end()

                threading.Thread(target=_run_job, daemon=True).start()
                try:
                    while True:
                        item = await asyncio.to_thread(streamer.q.get)
                        if item is streamer._end:
                            break
                        await ws.send_text(json.dumps({"type": "set", "text": item}))
                    await ws.send_text(json.dumps({"type": "done"}))
                except WebSocketDisconnect:
                    stop_event.set()
                    raise
                except Exception:
                    stop_event.set()
                    raise
                finally:
                    history.append({"role": "assistant", "content": streamer.last_text})
                    if len(history) > MAX_HISTORY_MESSAGES:
                        history = history[-MAX_HISTORY_MESSAGES:]
                    in_flight = False
        except WebSocketDisconnect:
            return
        except Exception as exc:  # noqa: BLE001
            try:
                await ws.send_text(json.dumps({"type": "error", "message": repr(exc)}))
            except Exception:  # noqa: BLE001
                pass

    return app
