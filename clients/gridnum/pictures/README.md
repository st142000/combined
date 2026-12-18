# Still Pictures & Marketing Graphics (`pictures/`)

Create one self-contained subdirectory per picture, thumbnail, banner, or poster deliverable:

```text
pictures/<picture_slug>/
├── create_thumbnail.py   # Or create_banner.py / asset.py
└── renders/              # Final PNG / WebP / SVG exports (.gitignored)
```

Clone `_sample_picture/` as your starting point for thumbnails, social banners, wallpapers, and infographics.

## Common Export Commands
```bash
python clients/<client>/pictures/<picture_slug>/create_thumbnail.py
# Or from a still-frame GameScene script:
python my_graphic.py --still 0 --4k -o renders/cover.png
```
