#!/bin/sh
# setup_bh_os.sh - turn a fresh Debian/Ubuntu desktop VM into "BH OS" v0 (Oct 21, 2026). Run as root:
#   sudo sh setup_bh_os.sh /path/to/bhcore
# What it does: installs the BH tools, registers .bhi as its own file type (by its signature, not just the name),
# makes .bhi open in the BHI Viewer on double-click, and gives the file manager .bhi thumbnails.
# Not a new kernel: a normal small Linux with BH built in. Undo: sudo sh setup_bh_os.sh --remove
set -e
if [ "$1" = "--remove" ]; then
  rm -rf /opt/bh /usr/local/bin/bhi /usr/local/bin/bhv /usr/local/bin/bhi-view /usr/local/bin/bhi-thumb \
         /usr/share/applications/bhi-viewer.desktop /usr/share/thumbnailers/bhi.thumbnailer /usr/share/mime/packages/bh.xml
  update-mime-database /usr/share/mime; update-desktop-database /usr/share/applications || true
  echo "BH tools removed"; exit 0
fi
SRC="${1:-$(dirname "$0")/..}"
apt-get update
apt-get install -y python3 python3-numpy python3-pil python3-pil.imagetk python3-tk gcc ffmpeg shared-mime-info desktop-file-utils
mkdir -p /opt/bh
cp "$SRC"/*.py "$SRC"/*.c /opt/bh/
[ -d "$SRC/models" ] && cp -r "$SRC/models" /opt/bh/ || mkdir -p /opt/bh/models
[ -d "$SRC/viewer" ] && cp -r "$SRC/viewer" /opt/bh/
cd /opt/bh && gcc -O2 -shared -fPIC -o libbhcore.so bhcore.c && gcc -O2 -shared -fPIC -o libbhi_v1.so bhi_v1_core.c
cat > /usr/local/bin/bhi <<'X'
#!/bin/sh
exec python3 /opt/bh/bhi2.py "$@"
X
cat > /usr/local/bin/bhv <<'X'
#!/bin/sh
exec python3 /opt/bh/bhv.py "$@"
X
cat > /usr/local/bin/bhi-view <<'X'
#!/bin/sh
exec python3 /opt/bh/bhi_view.py "$@"
X
cat > /usr/local/bin/bhi-thumb <<'X'
#!/bin/sh
# bhi-thumb INPUT OUTPUT SIZE  (freedesktop thumbnailer)
exec python3 /opt/bh/bhi_view.py "$1" --thumb "$2" "${3:-256}"
X
chmod +x /usr/local/bin/bhi /usr/local/bin/bhv /usr/local/bin/bhi-view /usr/local/bin/bhi-thumb
mkdir -p /usr/share/mime/packages /usr/share/thumbnailers
cat > /usr/share/mime/packages/bh.xml <<'X'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="image/x-bhi">
    <comment>BH picture</comment>
    <magic priority="80"><match type="string" offset="0" value="\x89BHI\r\n\x1a\n"/></magic>
    <glob pattern="*.bhi"/>
  </mime-type>
  <mime-type type="video/x-bhv">
    <comment>BH video</comment>
    <magic priority="80"><match type="string" offset="0" value="\x89BHV\r\n\x1a\n"/></magic>
    <glob pattern="*.bhv"/>
  </mime-type>
</mime-info>
X
cat > /usr/share/applications/bhi-viewer.desktop <<'X'
[Desktop Entry]
Type=Application
Name=BHI Viewer
Comment=Open BH pictures (.bhi) and see their promise
Exec=bhi-view %f
MimeType=image/x-bhi;
Terminal=false
Categories=Graphics;Viewer;
X
cat > /usr/share/thumbnailers/bhi.thumbnailer <<'X'
[Thumbnailer Entry]
TryExec=bhi-thumb
Exec=bhi-thumb %i %o %s
MimeType=image/x-bhi;
X
update-mime-database /usr/share/mime
update-desktop-database /usr/share/applications || true
xdg-mime default bhi-viewer.desktop image/x-bhi 2>/dev/null || true
echo "BH OS v0 ready: double-click any .bhi; try 'bhi encode photo.png photo.bhi --x 8'"
