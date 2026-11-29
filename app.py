"""Gradio UI for HomeIMG (or any exported AuroraIMG2-style model), reachable from a phone on the same network.

  python app.py                                  # cpral/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000 from the Hub
  python app.py --model exports/muloco50m        # a local export
  python app.py --port 7860 --gpu 0

Then open http://<this machine's LAN IP>:7860 on the phone (the address is printed at startup).
"""
import argparse
import hashlib
import json
import os
import random
import socket
from pathlib import Path

# Configure CUDA allocation before Gradio/diffusers can import torch.
# Preserve other allocator options while enabling expandable segments for this UI.
_alloc_conf = os.environ.get("PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
_alloc_options = [option for option in _alloc_conf.split(",")
                  if option.strip() and option.strip().split(":", 1)[0] != "expandable_segments"]
_alloc_options.append("expandable_segments:True")
os.environ["PYTORCH_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(_alloc_options)

import gradio as gr
import torch
from diffusers import DiffusionPipeline

DEFAULT_MODEL = "cpral/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000"


def browser_callback(model, arguments, body):
    """Client-only persistence: no shared Python state or server-side prompt history."""
    key = "homeimg-ui-v1-" + hashlib.sha256(model.encode()).hexdigest()[:16]
    return f"""({arguments}) => {{
        const key = {json.dumps(key)};
        let saved = {{}};
        try {{ saved = JSON.parse(localStorage.getItem(key) || '{{}}') || {{}}; }} catch (_) {{}}
        const store = () => {{
            try {{ localStorage.setItem(key, JSON.stringify(saved)); }}
            catch (error) {{ console.warn('HomeIMG: cannot persist browser state', error); }}
        }};
        {body}
    }}"""

EXAMPLES = [
    "a red fox sitting in a snowy forest at sunrise, photograph",
    "a futuristic city skyline at night with neon lights reflected in the rain",
    "a bowl of fresh strawberries on a wooden table, soft natural light",
    "a watercolor painting of a lighthouse on a rocky coast",
    "a small robot reading a book in a cozy library",
    "an astronaut riding a horse on the moon, digital art",
    # Polish, for bilingual models (HomeIMG-641M-PL-EN-*)
    "rudy lis siedzący w zaśnieżonym lesie o wschodzie słońca, fotografia",
    "akwarela przedstawiająca latarnię morską na skalistym wybrzeżu",
    "mały robot czytający książkę w przytulnej bibliotece",
]


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hub repo or local export dir")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cfg", type=float, default=3.0,
                   help="default CFG slider value (3 for this DanceOPD release)")
    p.add_argument("--t-shift", type=float, default=6.0, help="default time shift slider value")
    p.add_argument("--no-cpu-offload", action="store_true", help="keep all models on GPU (uses more VRAM)")
    args = p.parse_args()
    if Path(args.model).is_absolute() and not (Path(args.model) / "model_index.json").is_file():
        p.error(f"Missing local Diffusers export: {args.model} (expected model_index.json)")

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    pipe = DiffusionPipeline.from_pretrained(args.model, custom_pipeline=args.model, trust_remote_code=True)
    if device != "cpu":
        pipe.vae.to(torch.bfloat16)
        pipe.vae.enable_tiling()
        if args.no_cpu_offload:
            pipe.to(device)
        else:
            # Older local exports do not declare this sequence themselves.
            pipe.model_cpu_offload_seq = "text_encoder->transformer->vae"
            pipe.enable_model_cpu_offload(device=device)
    pipe.set_progress_bar_config(disable=True)

    def generate(prompt, steps, cfg, seed, count, res, t_shift):
        if not prompt.strip():
            raise gr.Error("Type a prompt first")
        seed = random.randrange(2**31) if seed < 0 else int(seed)
        images = []
        for i in range(int(count)):  # one call per image so "seed + i" reproduces each one on its own
            g = torch.Generator(device=device).manual_seed(seed + i)
            try:
                images.append(pipe(prompt, num_inference_steps=int(steps), guidance_scale=float(cfg), generator=g,
                                   resolution=int(res), time_shift=float(t_shift)).images[0])
            except torch.OutOfMemoryError:
                # Pipeline cleanup normally runs at the end of a successful call only.
                pipe.maybe_free_model_hooks()
                torch.cuda.empty_cache()
                raise gr.Error("Brak pamięci GPU. Zmniejsz rozdzielczość i spróbuj ponownie.") from None
        return images, f"seed {seed}" + (f" … {seed + int(count) - 1}" if count > 1 else "")

    with gr.Blocks(title="HomeIMG") as demo:
        gr.Markdown(f"### HomeIMG · {args.model.rstrip('/').split('/')[-1]}")
        prompt = gr.Textbox(label="Prompt", lines=3, placeholder="rudy lis siedzący w zaśnieżonym lesie o wschodzie słońca, fotografia")
        recent = gr.Dropdown(choices=[], label="Ostatnie 10 promptów (w tej przeglądarce)", interactive=True)
        go = gr.Button("Generate", variant="primary")
        gallery = gr.Gallery(label="Images", columns=2, height=512, object_fit="contain",
                             format="jpeg", interactive=False, buttons=["download"], preview=True)
        downloads = gr.HTML()
        info = gr.Markdown()
        with gr.Accordion("Settings", open=False):
            steps = gr.Slider(4, 100, value=50, step=1, label="Steps")
            cfg = gr.Slider(1.0, 8.0, value=args.cfg, step=0.25, label="CFG scale")
            t_shift = gr.Slider(0.5, 12.0, value=args.t_shift, step=0.25, label="Time shift")
            count = gr.Slider(1, 8, value=1, step=1, label="Images")
            res = gr.Slider(256, 3072, value=1024, step=64, label="Resolution (square)")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
        gr.Examples(EXAMPLES, inputs=prompt)
        inputs = [prompt, steps, cfg, seed, count, res, t_shift]
        # Save drafts on user input, not .change: restoring the page must not overwrite storage.
        names = ["prompt", "steps", "cfg", "seed", "count", "res", "t_shift"]
        for component, name in zip(inputs, names):
            component.input(None, component, None, queue=False,
                            js=browser_callback(args.model, "value",
                                f"saved[{json.dumps(name)}] = value; store();"))
        recent.input(None, recent, prompt, queue=False,
                     js=browser_callback(args.model, "value",
                         "saved.prompt = value || ''; store(); return saved.prompt;"))
        for component, name in ((gallery, "gallery"), (info, "info")):
            component.change(None, component, None, queue=False,
                             js=browser_callback(args.model, "value",
                                 f"if (value && value.length) {{ saved[{json.dumps(name)}] = value; store(); }}"))
        gallery.change(None, gallery, downloads, queue=False, js="""(items) => {
            const escape = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
                .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
            return (items || []).map((item, i) => {
                const image = item.image;
                if (!image?.url) return '';
                const url = new URL(image.url, window.location.href);
                if (url.origin !== window.location.origin) return '';
                const ext = /\\.png(?:$|[?])/i.test(url.pathname) ? 'png' : 'jpg';
                return `<a href="${escape(url.href)}" download="homeimg-${i + 1}.${ext}"
                    style="display:inline-block;margin:8px 16px 8px 0;text-decoration:underline">
                    Pobierz ${ext.toUpperCase()} · obraz ${i + 1}</a>`;
            }).join('');
        }""")
        demo.load(None, inputs, inputs + [recent, gallery, info], queue=False,
                  js=browser_callback(args.model, ", ".join(names), """
                      const history = Array.isArray(saved.history) ? saved.history.slice(0, 10) : [];
                      return [saved.prompt ?? prompt, saved.steps ?? steps, saved.cfg ?? cfg,
                          saved.seed ?? seed, saved.count ?? count, saved.res ?? res,
                          saved.t_shift ?? t_shift,
                          {__type__: 'update', choices: history.map(p => [p, p]), value: null},
                          saved.gallery || [], saved.info || ''];
                  """))
        submitted = gr.on([go.click, prompt.submit], None, inputs, recent, queue=False,
                         js=browser_callback(args.model, ", ".join(names), """
                             Object.assign(saved, {prompt, steps, cfg, seed, count, res, t_shift});
                             const text = prompt.trim();
                             const history = Array.isArray(saved.history) ? saved.history : [];
                             if (text) saved.history = [text, ...history.filter(p => p !== text)].slice(0, 10);
                             store();
                             return {__type__: 'update',
                                 choices: (saved.history || []).map(p => [p, p]), value: null};
                         """))
        submitted.then(generate, inputs, [gallery, info], api_name="generate", concurrency_limit=1)

    print(f"\nOpen on your phone: http://{lan_ip()}:{args.port}\n", flush=True)
    demo.queue(max_size=16).launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
