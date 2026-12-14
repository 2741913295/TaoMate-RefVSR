"""Gradio Web UI for the persistent TaoMate-RefVSR FastAPI inference service."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import httpx


def _format_health(data: dict[str, Any]) -> str:
    status = data.get("status", "unknown")
    badge = "🟢 已就绪" if data.get("model_loaded") else "🟡 加载中"
    queued = data.get("queued_jobs", 0)
    max_q = data.get("max_queue_size", 20)
    running = data.get("running_job_id") or "空闲"
    vram_alloc = data.get("vram_allocated_gb", 0.0)
    vram_res = data.get("vram_reserved_gb", 0.0)
    ram = data.get("ram_gb", 0.0)
    ram_peak = data.get("ram_peak_gb", 0.0)
    device = data.get("device", "-")
    return (
        f"**服务状态**: {badge} (`{status}`) | **设备**: `{device}` | "
        f"**队列**: `{queued} / {max_q}` | **运行中**: `{running}`\n\n"
        f"**显存**: 已分配 `{vram_alloc:.2f} GiB` / 保留 `{vram_res:.2f} GiB` | "
        f"**主机内存**: 当前 `{ram:.2f} GiB` / 峰值 `{ram_peak:.2f} GiB`"
    )


def _fetch_health(api_url: str) -> str:
    url = api_url.rstrip("/")
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{url}/health")
            resp.raise_for_status()
            return _format_health(resp.json())
    except Exception as exc:
        return f"🔴 无法连接后端服务 `{url}`：{type(exc).__name__}: {exc}"


def _fetch_jobs_table(api_url: str) -> list[list[Any]]:
    url = api_url.rstrip("/")
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{url}/v1/jobs")
            resp.raise_for_status()
            jobs = resp.json().get("jobs", [])
    except Exception:
        return []

    rows: list[list[Any]] = []
    for job in jobs:
        metrics = job.get("metrics") or {}
        elapsed = metrics.get("total_inference_sec")
        elapsed_str = f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "-"
        pos = job.get("queue_position")
        pos_str = str(pos) if pos is not None else "-"
        rows.append(
            [
                job.get("job_id", ""),
                job.get("original_filename", ""),
                job.get("status", ""),
                job.get("stage", ""),
                pos_str,
                elapsed_str,
                job.get("created_at", ""),
            ]
        )
    return rows


def _download_result(api_url: str, job_id: str, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    target = download_dir / f"{job_id}_restored.mp4"
    url = f"{api_url.rstrip('/')}/v1/jobs/{job_id}/result"
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            tmp = target.with_suffix(".mp4.part")
            with tmp.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            tmp.replace(target)
    return target


def _format_job_status(job: dict[str, Any], elapsed_wait: float | None = None) -> str:
    jid = job.get("job_id", "-")
    status = job.get("status", "-")
    stage = job.get("stage", "-")
    detail = job.get("stage_detail", "")
    pos = job.get("queue_position")
    lines = [
        f"- **Job ID**: `{jid}`",
        f"- **状态**: `{status}` | **当前阶段**: `{stage}` ({detail})",
    ]
    if pos is not None:
        lines.append(f"- **当前排队位置**: 第 `{pos}` 位")
    if elapsed_wait is not None:
        lines.append(f"- **页面已追踪耗时**: `{elapsed_wait:.1f} s`")
    metrics = job.get("metrics")
    if isinstance(metrics, dict):
        total = metrics.get("total_inference_sec")
        mem = metrics.get("memory") or {}
        if total is not None:
            lines.append(
                f"- **推理总耗时**: `{total:.2f} s` | "
                f"**峰值显存**: `{mem.get('peak_vram_allocated_gb', 0):.2f} GiB` "
                f"(保留 `{mem.get('peak_vram_reserved_gb', 0):.2f} GiB`)"
            )
    if job.get("error"):
        lines.append(f"- **错误信息**: `{job['error']}`")
    return "\n".join(lines)


def build_ui(*, default_api_url: str, download_dir: Path):
    import gradio as gr

    def submit_and_track(
        api_url: str,
        video_path: str | None,
        scale: int,
        steps: int,
        sigma: float,
        seed: int,
        encoder: str,
        size: str,
        tight_align: bool,
    ):
        if not video_path:
            yield (
                "⚠️ 请先上传一个输入视频文件。",
                "",
                None,
                None,
                None,
                _fetch_health(api_url),
                _fetch_jobs_table(api_url),
            )
            return

        src = Path(video_path)
        if not src.is_file():
            yield (
                f"⚠️ 找不到上传文件：`{video_path}`",
                "",
                None,
                None,
                None,
                _fetch_health(api_url),
                _fetch_jobs_table(api_url),
            )
            return

        base_url = api_url.rstrip("/")
        data = {
            "scale": str(int(scale)),
            "steps": str(int(steps)),
            "sigma": str(float(sigma)),
            "seed": str(int(seed)),
            "encoder": str(encoder),
            "tight_align": "true" if tight_align else "false",
        }
        if size and size.strip():
            data["size"] = size.strip()

        yield (
            f"⬆️ 正在上传 `{src.name}` 到后端服务 `{base_url}`...",
            "",
            None,
            None,
            None,
            _fetch_health(base_url),
            _fetch_jobs_table(base_url),
        )

        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
                with src.open("rb") as fh:
                    resp = client.post(
                        f"{base_url}/v1/jobs",
                        files={"file": (src.name, fh, "application/octet-stream")},
                        data=data,
                    )
            if resp.status_code >= 400:
                detail = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:
                    pass
                yield (
                    f"❌ 提交失败 (HTTP {resp.status_code})：{detail}",
                    "",
                    None,
                    None,
                    None,
                    _fetch_health(base_url),
                    _fetch_jobs_table(base_url),
                )
                return
            job = resp.json()
        except Exception as exc:
            yield (
                f"❌ 无法提交任务到 `{base_url}`：{type(exc).__name__}: {exc}",
                "",
                None,
                None,
                None,
                _fetch_health(base_url),
                _fetch_jobs_table(base_url),
            )
            return

        job_id = job["job_id"]
        t_start = time.perf_counter()
        yield (
            _format_job_status(job, 0.0),
            job_id,
            None,
            None,
            job,
            _fetch_health(base_url),
            _fetch_jobs_table(base_url),
        )

        while True:
            time.sleep(2.0)
            try:
                with httpx.Client(timeout=15.0) as client:
                    poll = client.get(f"{base_url}/v1/jobs/{job_id}")
                    poll.raise_for_status()
                    job = poll.json()
            except Exception as exc:
                yield (
                    f"⚠️ 轮询任务 `{job_id}` 暂时异常（将继续重试）：{exc}",
                    job_id,
                    None,
                    None,
                    job,
                    _fetch_health(base_url),
                    _fetch_jobs_table(base_url),
                )
                continue

            status = job.get("status")
            elapsed = time.perf_counter() - t_start
            if status == "succeeded":
                try:
                    out_file = _download_result(base_url, job_id, download_dir)
                except Exception as exc:
                    yield (
                        f"⚠️ 任务已完成但拉取视频失败：{exc}",
                        job_id,
                        None,
                        None,
                        job,
                        _fetch_health(base_url),
                        _fetch_jobs_table(base_url),
                    )
                    return
                yield (
                    _format_job_status(job, elapsed),
                    job_id,
                    str(out_file),
                    str(out_file),
                    job.get("metrics") or job,
                    _fetch_health(base_url),
                    _fetch_jobs_table(base_url),
                )
                return

            if status in ("failed", "cancelled"):
                yield (
                    _format_job_status(job, elapsed),
                    job_id,
                    None,
                    None,
                    job,
                    _fetch_health(base_url),
                    _fetch_jobs_table(base_url),
                )
                return

            yield (
                _format_job_status(job, elapsed),
                job_id,
                None,
                None,
                job,
                _fetch_health(base_url),
                _fetch_jobs_table(base_url),
            )

    def fetch_existing_job(api_url: str, job_id: str):
        jid = (job_id or "").strip()
        if not jid:
            return "⚠️ 请输入要查询的 Job ID。", None, None, None, _fetch_health(api_url), _fetch_jobs_table(api_url)
        base_url = api_url.rstrip("/")
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(f"{base_url}/v1/jobs/{jid}")
                if resp.status_code == 404:
                    return f"⚠️ 未找到任务 `{jid}`。", None, None, None, _fetch_health(base_url), _fetch_jobs_table(base_url)
                resp.raise_for_status()
                job = resp.json()
        except Exception as exc:
            return f"❌ 查询失败：{exc}", None, None, None, _fetch_health(base_url), _fetch_jobs_table(base_url)

        out_path = None
        if job.get("status") == "succeeded":
            try:
                out_path = str(_download_result(base_url, jid, download_dir))
            except Exception as exc:
                return f"⚠️ 任务已完成但下载失败：{exc}", None, None, job, _fetch_health(base_url), _fetch_jobs_table(base_url)
        return (
            _format_job_status(job),
            out_path,
            out_path,
            job.get("metrics") or job,
            _fetch_health(base_url),
            _fetch_jobs_table(base_url),
        )

    def delete_existing_job(api_url: str, job_id: str):
        jid = (job_id or "").strip()
        if not jid:
            return "⚠️ 请输入要取消/删除的 Job ID。", _fetch_health(api_url), _fetch_jobs_table(api_url)
        base_url = api_url.rstrip("/")
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.delete(f"{base_url}/v1/jobs/{jid}")
                if resp.status_code >= 400:
                    detail = resp.text
                    try:
                        detail = resp.json().get("detail", detail)
                    except Exception:
                        pass
                    return f"❌ 操作失败 (HTTP {resp.status_code})：{detail}", _fetch_health(base_url), _fetch_jobs_table(base_url)
        except Exception as exc:
            return f"❌ 请求异常：{exc}", _fetch_health(base_url), _fetch_jobs_table(base_url)
        return f"🗑️ 已取消/清理任务 `{jid}`。", _fetch_health(base_url), _fetch_jobs_table(base_url)

    def refresh_dashboard(api_url: str):
        return _fetch_health(api_url), _fetch_jobs_table(api_url)

    with gr.Blocks(title="TaoMate-RefVSR 视频超分服务") as demo:
        gr.Markdown(
            "# TaoMate-RefVSR 严格无损视频超分工作台\n"
            "对接常驻单卡 FastAPI 异步队列服务（零模型重载 · `cuDNN SDPA` · 自适应头分组精确注意力，支持最高 1080p→4K）。"
        )

        with gr.Row():
            api_url_box = gr.Textbox(
                label="后端 FastAPI 地址",
                value=default_api_url,
                scale=4,
            )
            refresh_btn = gr.Button("🔄 刷新服务与队列状态", scale=1)

        health_md = gr.Markdown(_fetch_health(default_api_url))

        with gr.Row():
            with gr.Column(scale=1):
                input_video = gr.Video(label="输入视频（支持 MP4 / MOV / MKV 等）")
                with gr.Row():
                    scale_radio = gr.Radio(
                        choices=[2, 3, 4],
                        value=2,
                        label="超分倍率 (scale)",
                    )
                    steps_radio = gr.Radio(
                        choices=[2, 1],
                        value=2,
                        label="去噪步数 (steps)",
                    )
                with gr.Row():
                    sigma_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        step=0.05,
                        value=0.5,
                        label="初始噪声强度 (sigma)",
                    )
                    seed_input = gr.Number(
                        value=42,
                        precision=0,
                        label="随机种子 (seed)",
                    )
                with gr.Row():
                    encoder_radio = gr.Radio(
                        choices=["libx264", "nvenc"],
                        value="libx264",
                        label="单遍导出编码器",
                    )
                    size_input = gr.Textbox(
                        label="可选中心裁剪尺寸（如 1920x1080）",
                        placeholder="留空则按 输入尺寸 × scale",
                    )
                tight_align_cb = gr.Checkbox(
                    value=False,
                    label="紧凑画布对齐 (--tight-align：16px 对齐替代 128px，零像素偏移，2K 再省 ~10% / 4K 再省 ~11%)",
                )
                submit_btn = gr.Button("🚀 提交超分任务并实时追踪", variant="primary")

            with gr.Column(scale=1):
                status_md = gr.Markdown("等待提交任务...")
                output_video = gr.Video(label="超分成片预览")
                output_file = gr.File(label="下载超分 MP4 文件")
                with gr.Accordion("任务详细指标 (JSON)", open=False):
                    metrics_json = gr.JSON(label="Metrics / Job Info")

        gr.Markdown("### 📋 单卡 FIFO 任务队列（最大排队数 20）")
        with gr.Row():
            job_id_box = gr.Textbox(
                label="Job ID（可粘贴历史 ID 拉取成片或取消排队）",
                scale=3,
            )
            query_btn = gr.Button("🔍 查询 / 拉取成片", scale=1)
            delete_btn = gr.Button("🗑️ 取消 / 删除任务", scale=1)

        jobs_table = gr.Dataframe(
            headers=["Job ID", "文件名", "状态", "阶段", "排队位置", "耗时", "创建时间"],
            value=_fetch_jobs_table(default_api_url),
            interactive=False,
        )

        submit_btn.click(
            fn=submit_and_track,
            inputs=[
                api_url_box,
                input_video,
                scale_radio,
                steps_radio,
                sigma_slider,
                seed_input,
                encoder_radio,
                size_input,
                tight_align_cb,
            ],
            outputs=[
                status_md,
                job_id_box,
                output_video,
                output_file,
                metrics_json,
                health_md,
                jobs_table,
            ],
        )

        query_btn.click(
            fn=fetch_existing_job,
            inputs=[api_url_box, job_id_box],
            outputs=[
                status_md,
                output_video,
                output_file,
                metrics_json,
                health_md,
                jobs_table,
            ],
        )

        delete_btn.click(
            fn=delete_existing_job,
            inputs=[api_url_box, job_id_box],
            outputs=[status_md, health_md, jobs_table],
        )

        refresh_btn.click(
            fn=refresh_dashboard,
            inputs=[api_url_box],
            outputs=[health_md, jobs_table],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Backend FastAPI base URL")
    parser.add_argument("--host", default="127.0.0.1", help="Gradio bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Gradio bind port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=root / "outputs" / "gradio_cache",
        help="Local cache folder for downloaded restored MP4 previews",
    )
    args = parser.parse_args(argv)

    demo = build_ui(default_api_url=args.api_url, download_dir=args.download_dir)
    demo.queue(default_concurrency_limit=8).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
