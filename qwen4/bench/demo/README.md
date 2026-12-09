# The film at the top of the README

`docs/media/qwen4.mp4` and the `qwen4.avif` on the front page are drawn by `demo.js`: a canvas renderer in plain
JavaScript where the whole film is one pure function of time. Open `index.html` in a browser and it plays live;
`render.mjs` steps the same function frame by frame in headless Chrome and hands the frames to ffmpeg. Rendering
needs no GPU.

```bash
cd qwen4/bench/demo
npm install
node render.mjs                        # docs/media/qwen4.mp4 (1080p60) + qwen4.avif (720p30)
node render.mjs --stills 9,27.5,53     # PNG stills in ./stills
node render.mjs --from 36 --to 60      # one slice, for iterating on a scene
CHROME=/path/to/chrome node render.mjs # an installed Chrome instead of puppeteer's
```

Where the pixels come from:

- **One request.** `bench/demo_capture.py single` records one lane per mode from a running server: `MODE=conc`
  (one token per step), `MODE=mtp` and `MODE=dflash`, each as the launcher starts it (`conc` with `MML=4096`, so
  that the file to edit fits). Requests are greedy, and every streamed chunk is kept with the time it arrived and
  its tokens by the server's own count. The two races replay `conc` and `dflash`: at race time T a lane shows
  exactly the chunks that had arrived by T. Nothing is sped up or interpolated. The summary shows all three modes'
  rates.
- **Ninety-six at once.** `bench/demo_capture.py batch 96 90` is `bench/sustain2.py`'s closed loop with a record
  of every request (when it was sent, got its first token and ended) and of the tokens of every tenth of a second.
  Each lane replays one of the client's 96 workers, its bar moving evenly between a request's first and last
  token. The counters and the chart are the recorded tokens, and the rate is measured as `sustain2.py` measures
  it. The time-lapse part carries its speed on every frame.

Re-cut after a new capture: `python build_data.py REC_DIR` (the directory with the recordings; see its docstring),
then `node render.mjs`.
