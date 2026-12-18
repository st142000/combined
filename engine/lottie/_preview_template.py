"""HTML, CSS, and JavaScript template fragments for the interactive Lottie browser preview."""

__all__ = ["PREVIEW_HTML_TEMPLATE"]

PREVIEW_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>__TITLE__ — __W__x__H__ (__SIZE_KB__ KB)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/bodymovin/5.12.2/lottie.min.js"></script>
  <style>
    :root {
      --bg: #0B0F19;
      --panel: #161F30;
      --border: #26354D;
      --accent: #00E5FF;
      --accent-glow: rgba(0, 229, 255, 0.25);
      --text: #F0F4FA;
      --muted: #8CA0BA;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 24px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: 0.5px;
    }
    .badge {
      background: var(--accent-glow);
      color: var(--accent);
      border: 1px solid var(--accent);
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
    }
    .meta-bar { display: flex; gap: 16px; font-size: 13px; color: var(--muted); }
    .meta-bar span strong { color: var(--text); }
    main {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
      overflow: hidden;
      padding: 30px;
    }
    #lottie-stage {
      width: min(__W__px, 90vw, calc(80vh * __W__ / __H__));
      height: auto;
      aspect-ratio: __W__ / __H__;
      filter: drop-shadow(0 20px 40px rgba(0,0,0,0.5));
      transition: background 0.2s ease;
      border-radius: 12px;
    }
    .offline-banner {
      display: none;
      padding: 16px 24px;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
      border-radius: 10px;
      text-align: center;
      font-size: 14px;
    }
    .bg-dark { background: transparent; }
    .bg-light { background: #FFFFFF !important; }
    .bg-checker {
      background-color: #1a2233 !important;
      background-image: linear-gradient(45deg, #121824 25%, transparent 25%),
                        linear-gradient(-45deg, #121824 25%, transparent 25%),
                        linear-gradient(45deg, transparent 75%, #121824 75%),
                        linear-gradient(-45deg, transparent 75%, #121824 75%);
      background-size: 20px 20px;
      background-position: 0 0, 0 10px, 10px -10px, -10px 0px;
    }
    footer {
      background: var(--panel);
      border-top: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .scrubber-row { display: flex; align-items: center; gap: 14px; }
    .time-code { font-family: monospace; font-size: 13px; color: var(--muted); min-width: 80px; }
    input[type=range] { flex: 1; accent-color: var(--accent); cursor: pointer; }
    .controls-row { display: flex; align-items: center; justify-content: space-between; }
    .btn-group { display: flex; gap: 8px; }
    button {
      background: #1f2a3f;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 13px;
      cursor: pointer;
      font-weight: 500;
      transition: all 0.15s ease;
    }
    button:hover { background: var(--border); border-color: var(--accent); }
    button.active { background: var(--accent); color: #05101a; border-color: var(--accent); font-weight: 700; }
    .theme-picker { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>__TITLE__</span>
      <span class="badge">Pure Vector</span>
    </div>
    <div class="meta-bar">
      <span>Canvas: <strong>__W__x__H__</strong></span>
      <span>Rate: <strong>__FPS__ FPS</strong></span>
      <span>Frames: <strong>__TOTAL_FRAMES__</strong> (__DURATION_SEC__s)</span>
      <span>Payload: <strong>__SIZE_KB__ KB</strong></span>
    </div>
  </header>

  <main id="stage-container">
    <div id="lottie-stage" class="bg-dark"></div>
    <div id="offline-banner" class="offline-banner">Unable to load Bodymovin player (<code>lottie.min.js</code>). Connect to the internet to preview live playback.</div>
  </main>

  <footer>
    <div class="scrubber-row">
      <button id="btn-play" onclick="togglePlay()">Pause</button>
      <input type="range" id="scrubber" min="0" max="__MAX_FRAME__" value="0" step="0.5" oninput="onScrub(this.value)">
      <div class="time-code"><span id="cur-frame">0</span> / __TOTAL_FRAMES__</div>
    </div>
    <div class="controls-row">
      <div class="btn-group">
        <button id="speed-05" onclick="setSpeed(0.5)">0.5x</button>
        <button id="speed-10" class="active" onclick="setSpeed(1.0)">1.0x</button>
        <button id="speed-15" onclick="setSpeed(1.5)">1.5x</button>
        <button id="speed-20" onclick="setSpeed(2.0)">2.0x</button>
        <button id="btn-loop" class="active" onclick="toggleLoop()">Loop: ON</button>
      </div>
      <div class="theme-picker">
        <span>Background:</span>
        <button onclick="setBg('dark')" class="active" id="bg-btn-dark">Dark</button>
        <button onclick="setBg('checker')" id="bg-btn-checker">Grid</button>
        <button onclick="setBg('light')" id="bg-btn-light">Light</button>
      </div>
    </div>
  </footer>

  <script>
    const animationData = __JSON_STR__;
    const maxScrubberFrame = __MAX_FRAME__;
    let isPlaying = true;
    let isLooping = true;
    let currentSpeed = 1.0;

    const scrubber = document.getElementById('scrubber');
    const curFrameEl = document.getElementById('cur-frame');
    const btnPlay = document.getElementById('btn-play');
    let anim = null;

    if (typeof lottie === 'undefined') {
      document.getElementById('lottie-stage').style.display = 'none';
      document.getElementById('offline-banner').style.display = 'block';
      isPlaying = false;
      btnPlay.innerText = 'Play';
    } else {
      anim = lottie.loadAnimation({
        container: document.getElementById('lottie-stage'),
        renderer: 'svg',
        loop: true,
        autoplay: true,
        animationData: animationData,
      });

      anim.addEventListener('enterFrame', (e) => {
        const f = Math.round(e.currentTime);
        scrubber.value = e.currentTime;
        curFrameEl.innerText = f;
      });

      anim.addEventListener('complete', () => {
        if (!isLooping) {
          isPlaying = false;
          btnPlay.innerText = 'Play';
        }
      });
    }

    function togglePlay() {
      if (!anim) return;
      if (isPlaying) {
        anim.pause();
        btnPlay.innerText = 'Play';
      } else {
        if (Math.round(anim.currentFrame) >= maxScrubberFrame && maxScrubberFrame > 0) {
          anim.goToAndPlay(0, true);
        } else {
          anim.play();
        }
        btnPlay.innerText = 'Pause';
      }
      isPlaying = !isPlaying;
    }

    function onScrub(val) {
      if (!anim) return;
      if (isPlaying) { anim.pause(); isPlaying = false; btnPlay.innerText = 'Play'; }
      anim.goToAndStop(parseFloat(val), true);
      curFrameEl.innerText = Math.round(val);
    }

    function setSpeed(speed) {
      currentSpeed = speed;
      if (anim) anim.setSpeed(speed);
      ['speed-05', 'speed-10', 'speed-15', 'speed-20'].forEach(id => {
        document.getElementById(id).classList.remove('active');
      });
      if (speed === 0.5) document.getElementById('speed-05').classList.add('active');
      if (speed === 1.0) document.getElementById('speed-10').classList.add('active');
      if (speed === 1.5) document.getElementById('speed-15').classList.add('active');
      if (speed === 2.0) document.getElementById('speed-20').classList.add('active');
    }

    function toggleLoop() {
      isLooping = !isLooping;
      if (anim) anim.loop = isLooping;
      const btn = document.getElementById('btn-loop');
      btn.innerText = isLooping ? 'Loop: ON' : 'Loop: OFF';
      btn.classList.toggle('active', isLooping);
    }

    function setBg(type) {
      const stage = document.getElementById('lottie-stage');
      stage.className = '';
      if (type === 'dark') stage.classList.add('bg-dark');
      if (type === 'light') stage.classList.add('bg-light');
      if (type === 'checker') stage.classList.add('bg-checker');
      ['bg-btn-dark', 'bg-btn-checker', 'bg-btn-light'].forEach(id => {
        document.getElementById(id).classList.remove('active');
      });
      document.getElementById('bg-btn-' + type).classList.add('active');
    }
  </script>
</body>
</html>
"""
