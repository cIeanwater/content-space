"""Podcast Script Generator, Show Notes Formatter, and Two-Tier Audio Synthesizer.

Supports:
- Natural Xiaoyuzhou (小宇宙) dual-host conversational dialogue (`主播林深` & `搭档知秋`)
  or solo host narration, paired with cumulative ``00:00`` Show Notes timestamps.
- Tier 1 Live Gemini TTS (`gemini-3.8-flash-lite-tts` via `google.genai.Client.interactions.create`).
- Tier 2 Deterministic Offline PCM WAV Fallback (24kHz 16-bit mono gentle ambient chord cadence).
"""

from __future__ import annotations

import array
import asyncio
import base64
import math
import re
import sys
import wave
from pathlib import Path

from content_space.contracts import CanonicalContentIR, MediaAsset
from content_space.pipeline.ir_parser import estimate_speaking_seconds, strip_markdown_to_plain


def format_mmss(total_seconds: float) -> str:
    """Format non-negative seconds into ``MM:SS`` timestamp format."""
    secs = max(0, int(round(total_seconds)))
    minutes, rem = divmod(secs, 60)
    return f"{minutes:02d}:{rem:02d}"


def _redact_secrets(message: str, secret: str | None = None) -> str:
    """Redact API keys or bearer tokens from any runtime diagnostic text."""
    text = str(message or "")
    if secret and len(secret) >= 6:
        text = text.replace(secret, "[REDACTED_KEY]")
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"AQ\.[0-9A-Za-z_\-]{16,}", "[REDACTED_KEY]", text)
    text = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", text, flags=re.IGNORECASE)
    return text[:240]


class PodcastAudioSynthesizer:
    """Builds Xiaoyuzhou podcast scripts, ``00:00`` Show Notes, and playable audio assets."""

    SAMPLE_RATE: int = 24000
    LIVE_TTS_MODEL: str = "gemini-3.8-flash-lite-tts"

    def build_podcast_script_and_shownotes(
        self,
        ir: CanonicalContentIR,
        dialogue_mode: bool = True,
    ) -> tuple[str, str]:
        """Transform ``CanonicalContentIR`` into a spoken script and cumulative ``00:00`` Show Notes."""
        thesis = strip_markdown_to_plain(ir.core_thesis) or ir.title
        script_blocks: list[str] = []
        timeline: list[tuple[str, str, str]] = []  # (mm:ss, chapter_title, summary)
        cumulative_sec = 0.0

        # 1. Opening Hook (00:00)
        if dialogue_mode:
            opening_lines = [
                f"主播林深：欢迎回到本期播客！今天我们要聊一个特别值得深挖的话题——《{ir.title}》。",
                f"搭档知秋：没错，很多人一看到这个主题就会好奇，它背后真正能落地的关键到底是什么？",
                f"主播林深：如果先用一句话给出今天的核心洞察，那就是：{thesis}。接下来我们一层一层拆开聊。",
            ]
        else:
            opening_lines = [
                f"主播林深：大家好，欢迎收听本期节目。今天我们一起深入聊聊《{ir.title}》。",
                f"主播林深：在正式展开之前，先分享今天最核心的一个判断：{thesis}。",
            ]

        opening_block = "\n".join(opening_lines)
        timeline.append((format_mmss(0.0), "开场与核心洞察", thesis[:72]))
        script_blocks.append(opening_block)
        cumulative_sec += estimate_speaking_seconds(opening_block, min_seconds=12.0)

        # 2. Conversational Section Walkthrough
        cohost_bridges = [
            "这个切入点很关键！那放在实际场景里，我们最应该抓住哪几个重点？",
            "听起来这里既需要认知升级，也需要具体抓手。展开说说背后的细节？",
            "我身边不少创作者和工程师也卡在这一步，这里有什么可以直接借鉴的经验？",
            "顺着刚才的逻辑往下推，这一部分最容易踩的坑或者核心突破口是什么？",
        ]

        for idx, sec in enumerate(ir.sections):
            chapter_ts = format_mmss(cumulative_sec)
            clean_narration = strip_markdown_to_plain(sec.narration_text or sec.body_markdown)
            points = [strip_markdown_to_plain(p) for p in sec.key_points[:3] if p.strip()]
            highlight = points[0] if points else sec.heading
            timeline.append((chapter_ts, sec.heading, highlight[:72]))

            if dialogue_mode:
                bridge = cohost_bridges[idx % len(cohost_bridges)]
                sec_lines = [
                    f"搭档知秋：聊完了前面的铺垫，我们进入第 {idx + 1} 个维度「{sec.heading}」。{bridge}",
                    f"主播林深：{clean_narration}",
                ]
                if len(points) >= 2:
                    sec_lines.append(
                        f"搭档知秋：我帮你提炼一下，这里尤其要记住两点：第一，{points[0]}；第二，{points[1]}。"
                    )
                elif points:
                    sec_lines.append(f"搭档知秋：一句话划重点，其实就是：{points[0]}。")
            else:
                sec_lines = [
                    f"主播林深：接下来进入第 {idx + 1} 部分——{sec.heading}。{clean_narration}",
                ]
                if points:
                    sec_lines.append(f"主播林深：这一节的核心要点在于：{points[0]}。")

            sec_block = "\n".join(sec_lines)
            script_blocks.append(sec_block)
            cumulative_sec += max(15.0, estimate_speaking_seconds(sec_block, min_seconds=15.0))

        # 3. Closing Takeaway & CTA
        closing_ts = format_mmss(cumulative_sec)
        timeline.append((closing_ts, "总结复盘与听友互动", "核心行动建议与评论区话题讨论"))
        if dialogue_mode:
            closing_lines = [
                f"搭档知秋：不知不觉今天把《{ir.title}》从底层逻辑到实操路径都梳理了一遍。",
                f"主播林深：最后再帮大家收个尾——{thesis}。如果你在实践中有自己的体会，欢迎在小宇宙评论区打上时间戳告诉我们！",
                "搭档知秋：别忘了点击订阅，我们下期节目再见！",
            ]
        else:
            closing_lines = [
                f"主播林深：以上就是本期关于《{ir.title}》的全部内容。总结起来就是：{thesis}。",
                "主播林深：欢迎在小宇宙评论区留下你的看法并订阅本节目，我们下期见！",
            ]
        script_blocks.append("\n".join(closing_lines))

        full_script = "\n\n".join(script_blocks)

        # Build formatted Xiaoyuzhou Show Notes
        hosts_label = "主播林深 × 搭档知秋" if dialogue_mode else "主播林深"
        tags_line = " ".join(f"#{t}" for t in ir.tags[:6]) if ir.tags else "#深度播客 #知识拆解"
        shownotes_lines = [
            f"【本期导览】{ir.title}",
            f"常驻主播：{hosts_label}",
            "",
            f"💡 核心洞察：{thesis}",
            "",
            "⏱️ 时间轴（点击时间戳可直达对应段落）：",
        ]
        for ts, ch_title, ch_desc in timeline:
            shownotes_lines.append(f"{ts} {ch_title} —— {ch_desc}")

        shownotes_lines.extend(
            [
                "",
                "📌 本期金句与要点：",
                *[f"• {strip_markdown_to_plain(s.key_points[0])}" for s in ir.sections[:4] if s.key_points],
                "",
                f"🏷️ 话题标签：{tags_line}",
            ]
        )
        show_notes = "\n".join(shownotes_lines).strip()
        return full_script, show_notes

    async def synthesize_audio(
        self,
        narration_text: str,
        output_path: Path | str,
        gemini_api_key: str | None = None,
        allow_live_api: bool = False,
    ) -> tuple[MediaAsset, str]:
        """Synthesize voiceover/podcast audio via Gemini 3.8 TTS or offline 24kHz PCM WAV fallback."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clean_text = (narration_text or "").strip() or "欢迎收听本期内容。"

        fallback_note = ""
        if allow_live_api and gemini_api_key and gemini_api_key.strip():
            try:
                asset = await asyncio.to_thread(
                    self._call_live_gemini_tts,
                    clean_text,
                    out_path,
                    gemini_api_key.strip(),
                )
                return asset, self.LIVE_TTS_MODEL
            except Exception as exc:
                fallback_note = _redact_secrets(str(exc), gemini_api_key)

        # Tier 2: Deterministic standards-compliant 24kHz 16-bit mono PCM WAV
        duration_sec = round(min(max(3.0, len(clean_text) / 18.0), 15.0), 2)
        actual_duration = await asyncio.to_thread(
            self._write_deterministic_ambient_wav,
            out_path,
            duration_sec,
            clean_text,
        )

        meta: dict[str, object] = {
            "sample_rate": self.SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "engine": "deterministic_pcm_wav",
        }
        if fallback_note:
            meta["live_api_fallback_reason"] = fallback_note

        asset = MediaAsset(
            kind="audio",
            path=str(out_path),
            mime_type="audio/wav",
            duration_seconds=actual_duration,
            caption="Synthesized audio preview track (24kHz 16-bit PCM WAV)",
            metadata=meta,
        )
        return asset, "deterministic_pcm_wav"

    def _call_live_gemini_tts(
        self,
        narration_text: str,
        output_path: Path,
        api_key: str,
    ) -> MediaAsset:
        """Invoke ``google.genai`` Interactions API with ``gemini-3.8-flash-lite-tts``."""
        from google import genai

        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=self.LIVE_TTS_MODEL,
            input=narration_text[:4000],
        )
        output_audio = getattr(interaction, "output_audio", None)
        if output_audio is None or not getattr(output_audio, "data", None):
            raise RuntimeError("Gemini TTS response contained no output_audio.data payload.")

        raw_data = output_audio.data
        audio_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
        mime_type = getattr(output_audio, "mime_type", None) or "audio/wav"

        # If model returned raw L16 PCM without RIFF header, wrap in standard 24kHz WAV container
        if not audio_bytes.startswith(b"RIFF") and ("l16" in mime_type.lower() or "pcm" in mime_type.lower()):
            with wave.open(str(output_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.SAMPLE_RATE)
                wf.writeframes(audio_bytes)
            mime_type = "audio/wav"
        else:
            output_path.write_bytes(audio_bytes)

        duration = self._inspect_wav_duration(output_path) or estimate_speaking_seconds(narration_text)
        return MediaAsset(
            kind="audio",
            path=str(output_path),
            mime_type=mime_type,
            duration_seconds=round(duration, 2),
            caption="Gemini 3.8 Flash-Lite TTS Voiceover",
            metadata={"engine": self.LIVE_TTS_MODEL},
        )

    @staticmethod
    def _inspect_wav_duration(path: Path) -> float | None:
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                if rate > 0:
                    return frames / float(rate)
        except Exception:
            return None
        return None

    def _write_deterministic_ambient_wav(
        self,
        output_path: Path,
        duration_seconds: float,
        seed_text: str,
    ) -> float:
        """Generate a pleasant, gentle 24kHz 16-bit mono ambient chord cadence WAV in <30ms."""
        sr = self.SAMPLE_RATE
        total_frames = max(sr, int(round(duration_seconds * sr)))

        # Four warm harmonic progressions (exact integer Hz -> zero phase seam on 1-second buffers)
        progressions = [
            (262, 330, 392, 524),  # C major warm chord
            (220, 262, 330, 440),  # A minor 7 warm chord
            (175, 220, 262, 349),  # F major 7 warm chord
            (196, 247, 294, 392),  # G6 warm resolution
        ]
        # Deterministic rotation based on content seed so different scripts have subtle variation
        offset = sum(ord(ch) for ch in seed_text[:64]) % len(progressions)
        ordered_chords = progressions[offset:] + progressions[:offset]

        # Precompute four 1-second chord buffers (only 96,000 samples total -> ~15ms!)
        two_pi_over_sr = (2.0 * math.pi) / sr
        one_sec_buffers: list[array.array[int]] = []
        for f1, f2, f3, f4 in ordered_chords:
            w1 = f1 * two_pi_over_sr
            w2 = f2 * two_pi_over_sr
            w3 = f3 * two_pi_over_sr
            w4 = f4 * two_pi_over_sr
            cadence_w = 2.5 * two_pi_over_sr  # gentle 2.5 Hz speech-like breathing modulation
            buf = array.array(
                "h",
                (
                    int(
                        (0.72 + 0.28 * math.sin(cadence_w * n))
                        * (
                            2600.0 * math.sin(w1 * n)
                            + 1900.0 * math.sin(w2 * n)
                            + 1400.0 * math.sin(w3 * n)
                            + 900.0 * math.sin(w4 * n)
                        )
                    )
                    for n in range(sr)
                ),
            )
            one_sec_buffers.append(buf)

        # Assemble full PCM stream from precomputed 1-second chord blocks
        pcm = array.array("h")
        full_secs, rem_frames = divmod(total_frames, sr)
        for sec_idx in range(full_secs):
            pcm.extend(one_sec_buffers[sec_idx % len(one_sec_buffers)])
        if rem_frames > 0:
            pcm.extend(one_sec_buffers[full_secs % len(one_sec_buffers)][:rem_frames])

        # Smooth 0.2s fade-in and 0.3s fade-out to avoid any click/pop
        fade_in = min(int(0.20 * sr), len(pcm) // 4)
        fade_out = min(int(0.30 * sr), len(pcm) // 4)
        for i in range(fade_in):
            pcm[i] = int(pcm[i] * (i / float(fade_in)))
        for i in range(fade_out):
            idx = len(pcm) - 1 - i
            pcm[idx] = int(pcm[idx] * (i / float(fade_out)))

        if sys.byteorder != "little":
            pcm.byteswap()

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        return round(len(pcm) / float(sr), 2)
