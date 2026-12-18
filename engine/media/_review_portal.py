"""
engine/media/_review_portal.py
Client Review Portal UI & JS injection layer for WebPlayerExporter (Phase 7).

Injects zero-dependency review capabilities into the standalone HTML bundle:
  - Click-to-timestamp comment creation pinned to current frame & timecode
  - Drag-to-draw spatial bounding box overlay (normalized 0..1 coordinates)
  - Synced narration word-highlight ribbon (click word to seek)
  - Clickable timeline comment pins + structured `client_notes.json` export
"""

from __future__ import annotations

REVIEW_CSS = """
    .review-layout {
      display: grid;
      grid-template-columns: 1fr 340px;
      border-top: 1px solid var(--border);
      background: rgba(0, 0, 0, 0.2);
    }
    @media (max-width: 960px) {
      .review-layout { grid-template-columns: 1fr; }
    }
    .review-sidebar {
      border-left: 1px solid var(--border);
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-height: 520px;
      overflow-y: auto;
      background: rgba(0, 0, 0, 0.28);
    }
    .review-sidebar h4 {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.7px;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .review-overlay-canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: auto;
      cursor: crosshair;
      z-index: 5;
    }
    .transcript-ribbon {
      padding: 10px 16px;
      border-top: 1px solid var(--border);
      background: rgba(0, 0, 0, 0.35);
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      max-height: 92px;
      overflow-y: auto;
      font-size: 12px;
      line-height: 1.5;
    }
    .transcript-word {
      padding: 1px 5px;
      border-radius: 4px;
      cursor: pointer;
      color: var(--text);
      transition: background 0.12s ease, color 0.12s ease;
    }
    .transcript-word:hover { background: rgba(255,255,255,0.12); color: var(--text-bright); }
    .transcript-word.active {
      background: rgba(var(--accent-rgb), 0.25);
      color: var(--accent);
      font-weight: 700;
    }
    .note-pin {
      position: absolute;
      top: -4px;
      width: 8px;
      height: 14px;
      background: #ffcc33;
      border-radius: 2px;
      transform: translateX(-50%);
      cursor: pointer;
      z-index: 4;
      box-shadow: 0 0 6px rgba(255, 204, 51, 0.7);
    }
    .note-form {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 10px;
      border-radius: 8px;
      background: rgba(255,255,255,0.04);
      border: 1px solid var(--border);
    }
    .note-input, .note-author {
      width: 100%;
      background: rgba(0,0,0,0.45);
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text-bright);
      padding: 6px 8px;
      font-size: 12px;
      font-family: inherit;
      user-select: text;
      -webkit-user-select: text;
    }
    .note-card {
      padding: 8px 10px;
      border-radius: 8px;
      background: rgba(255,255,255,0.05);
      border: 1px solid var(--border);
      cursor: pointer;
      font-size: 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .note-card:hover { border-color: var(--accent); }
    .note-meta {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--accent);
      font-family: monospace;
    }
    .review-btn {
      background: var(--accent);
      color: #050812;
      border: none;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
    }
    .review-btn.secondary {
      background: rgba(255,255,255,0.08);
      color: var(--text-bright);
      border: 1px solid var(--border);
    }
"""

REVIEW_SIDEBAR_HTML = """
    <div class="transcript-ribbon" id="transcriptRibbon" style="display:none;"></div>
    <div class="review-sidebar" id="reviewSidebar">
      <h4>
        <span>Client Review Notes</span>
        <span class="badge" id="notesCount">0</span>
      </h4>
      <div style="font-size:11px;color:var(--text);">
        Click or drag a box on the stage to pin feedback at the current frame.
      </div>
      <div class="note-form">
        <input class="note-author" id="noteAuthor" type="text" placeholder="Reviewer name (e.g. Client)" value="Client" />
        <textarea class="note-input" id="noteText" rows="2" placeholder="Leave timestamped feedback or text/color change..."></textarea>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span id="pendingRegionTag" style="font-size:10px;font-family:monospace;color:var(--highlight);">No box selected</span>
          <div style="display:flex;gap:6px;">
            <button class="review-btn secondary" id="btnClearRegion" type="button">Clear Box</button>
            <button class="review-btn" id="btnAddNote" type="button">Pin Note</button>
          </div>
        </div>
      </div>
      <div id="notesList" style="display:flex;flex-direction:column;gap:8px;"></div>
      <button class="review-btn" id="btnExportNotes" type="button">Export client_notes.json</button>
    </div>
"""

REVIEW_JS_TEMPLATE = """
    (function() {
      const REVIEW_WORDS = __WP_REVIEW_WORDS__;
      const REVIEW_BEATS = __WP_REVIEW_BEATS__;
      const viewport = document.getElementById('viewport');
      const track = document.getElementById('timelineTrack');
      const ribbon = document.getElementById('transcriptRibbon');
      const notesList = document.getElementById('notesList');
      const notesCount = document.getElementById('notesCount');
      const noteText = document.getElementById('noteText');
      const noteAuthor = document.getElementById('noteAuthor');
      const pendingTag = document.getElementById('pendingRegionTag');
      const btnAddNote = document.getElementById('btnAddNote');
      const btnClearRegion = document.getElementById('btnClearRegion');
      const btnExportNotes = document.getElementById('btnExportNotes');

      if (!viewport || !notesList) return;

      // Inject interactive annotation overlay canvas inside viewport
      const overlay = document.createElement('canvas');
      overlay.className = 'review-overlay-canvas';
      viewport.appendChild(overlay);
      const octx = overlay.getContext('2d');

      const notes = [];
      let pendingRegion = null;
      let draggingBox = false;
      let startX = 0, startY = 0;

      function syncOverlaySize() {
        const r = viewport.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
          overlay.width = Math.round(r.width);
          overlay.height = Math.round(r.height);
        }
      }

      function drawOverlays(curFrame) {
        syncOverlaySize();
        octx.clearRect(0, 0, overlay.width, overlay.height);
        // Draw pending region box
        if (pendingRegion) {
          octx.strokeStyle = '#00e5ff';
          octx.lineWidth = 2;
          octx.setLineDash([6, 4]);
          octx.strokeRect(
            pendingRegion.x * overlay.width,
            pendingRegion.y * overlay.height,
            pendingRegion.w * overlay.width,
            pendingRegion.h * overlay.height
          );
          octx.setLineDash([]);
        }
        // Draw pinned note regions within +-4 frames of current frame
        notes.forEach((n, idx) => {
          if (n.region && Math.abs(n.frame - curFrame) <= 4) {
            octx.strokeStyle = '#ffcc33';
            octx.lineWidth = 2.5;
            octx.strokeRect(
              n.region.x * overlay.width,
              n.region.y * overlay.height,
              n.region.w * overlay.width,
              n.region.h * overlay.height
            );
            octx.fillStyle = 'rgba(255, 204, 51, 0.9)';
            octx.font = 'bold 12px sans-serif';
            octx.fillText('#' + (idx + 1), n.region.x * overlay.width + 4, n.region.y * overlay.height + 16);
          }
        });
      }

      overlay.addEventListener('mousedown', (e) => {
        if (e.button !== 0) return;
        if (window.AntigravityPlayer) window.AntigravityPlayer.pause();
        const r = overlay.getBoundingClientRect();
        startX = (e.clientX - r.left) / Math.max(1, r.width);
        startY = (e.clientY - r.top) / Math.max(1, r.height);
        draggingBox = true;
      });

      window.addEventListener('mousemove', (e) => {
        if (!draggingBox) return;
        const r = overlay.getBoundingClientRect();
        const cx = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        const cy = Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)));
        pendingRegion = {
          x: Number(Math.min(startX, cx).toFixed(4)),
          y: Number(Math.min(startY, cy).toFixed(4)),
          w: Number(Math.abs(cx - startX).toFixed(4)),
          h: Number(Math.abs(cy - startY).toFixed(4)),
        };
        pendingTag.textContent = `Box (${Math.round(pendingRegion.x*100)}%,${Math.round(pendingRegion.y*100)}%)`;
        drawOverlays(window.AntigravityPlayer ? window.AntigravityPlayer.getFrame() : 0);
      });

      window.addEventListener('mouseup', () => {
        if (!draggingBox) return;
        draggingBox = false;
        if (pendingRegion && pendingRegion.w < 0.015 && pendingRegion.h < 0.015) {
          // Single click: treat as point marker instead of region box
          pendingRegion = null;
          pendingTag.textContent = 'Timestamp pinned';
          if (window.AntigravityPlayer) window.AntigravityPlayer.toggle();
        }
        drawOverlays(window.AntigravityPlayer ? window.AntigravityPlayer.getFrame() : 0);
      });

      btnClearRegion.addEventListener('click', () => {
        pendingRegion = null;
        pendingTag.textContent = 'No box selected';
        drawOverlays(window.AntigravityPlayer ? window.AntigravityPlayer.getFrame() : 0);
      });

      function fmtTc(sec) {
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(2).padStart(5, '0');
        return String(m).padStart(2, '0') + ':' + s;
      }

      function renderNotes() {
        notesCount.textContent = String(notes.length);
        notesList.innerHTML = '';
        // Rebuild timeline pins
        track.querySelectorAll('.note-pin').forEach((el) => el.remove());
        const total = window.AntigravityPlayer ? window.AntigravityPlayer.getTotalFrames() : 1;

        notes.forEach((n, idx) => {
          const pin = document.createElement('div');
          pin.className = 'note-pin';
          pin.style.left = ((total > 1 ? n.frame / (total - 1) : 0) * 100) + '%';
          pin.title = `#${idx + 1} @ ${n.timecode_str}: ${n.text}`;
          pin.addEventListener('click', (e) => {
            e.stopPropagation();
            if (window.AntigravityPlayer) {
              window.AntigravityPlayer.pause();
              window.AntigravityPlayer.seek(n.frame);
            }
          });
          track.appendChild(pin);

          const card = document.createElement('div');
          card.className = 'note-card';
          card.innerHTML = `
            <div class="note-meta">
              <span>#${idx + 1} @ ${n.timecode_str} (F${n.frame + 1})</span>
              <span>${n.author}</span>
            </div>
            <div>${n.text.replace(/</g, '&lt;')}</div>
          `;
          card.addEventListener('click', () => {
            if (window.AntigravityPlayer) {
              window.AntigravityPlayer.pause();
              window.AntigravityPlayer.seek(n.frame);
            }
          });
          notesList.appendChild(card);
        });
      }

      btnAddNote.addEventListener('click', () => {
        const txt = (noteText.value || '').trim();
        if (!txt) return;
        const fps = __WP_FPS__ || 30;
        const frame = window.AntigravityPlayer ? window.AntigravityPlayer.getFrame() : 0;
        const tSec = Number((frame / fps).toFixed(3));
        let beatId = null;
        for (const b of REVIEW_BEATS) {
          if (frame >= b.start_frame && frame < b.start_frame + b.duration_frames) {
            beatId = b.beat_id;
            break;
          }
        }
        notes.push({
          id: notes.length + 1,
          frame: frame,
          timecode_s: tSec,
          timecode_str: fmtTc(tSec),
          beat_id: beatId,
          region: pendingRegion ? Object.assign({}, pendingRegion) : null,
          text: txt,
          author: (noteAuthor.value || 'Client').trim() || 'Client',
        });
        noteText.value = '';
        pendingRegion = null;
        pendingTag.textContent = 'No box selected';
        renderNotes();
        drawOverlays(frame);
      });

      btnExportNotes.addEventListener('click', () => {
        const payload = {
          project: document.title,
          exported_at: new Date().toISOString(),
          notes: notes,
        };
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'client_notes.json';
        a.click();
        URL.revokeObjectURL(url);
      });

      // Render word-level narration transcript ribbon if present
      const wordEls = [];
      if (Array.isArray(REVIEW_WORDS) && REVIEW_WORDS.length > 0 && ribbon) {
        ribbon.style.display = 'flex';
        REVIEW_WORDS.forEach((w) => {
          const span = document.createElement('span');
          span.className = 'transcript-word';
          span.textContent = w.word;
          span.dataset.start = String(w.start);
          span.dataset.end = String(w.end);
          span.addEventListener('click', () => {
            if (window.AntigravityPlayer) {
              window.AntigravityPlayer.pause();
              window.AntigravityPlayer.seek(Math.round(w.start * (__WP_FPS__ || 30)));
            }
          });
          ribbon.appendChild(span);
          wordEls.push({ el: span, start: Number(w.start), end: Number(w.end) });
        });
      }

      if (window.AntigravityPlayer) {
        const prevOnFrame = window.AntigravityPlayer.onFrame;
        window.AntigravityPlayer.onFrame = function(frameIdx, timeSec) {
          if (typeof prevOnFrame === 'function') prevOnFrame(frameIdx, timeSec);
          drawOverlays(frameIdx);
          for (const item of wordEls) {
            if (timeSec >= item.start && timeSec <= item.end + 0.05) {
              item.el.classList.add('active');
            } else {
              item.el.classList.remove('active');
            }
          }
        };
      }
      window.AntigravityReview = {
        getNotes: () => notes.slice(),
        exportNotesJSON: () => JSON.stringify({ project: document.title, notes: notes }, null, 2),
      };
      drawOverlays(0);
    })();
"""
