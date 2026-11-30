#!/bin/bash
# go2_video_stream.py on the Go2 dock: the system python3 (GStreamer + PyGObject), not the venv; restarted if it
# ever exits (a crash shows in web-logs/video.log with a Python and native stack: -X faulthandler)
pkill -f "^bash .*run_video_loop" ; pkill -f "^python3 -X faulthandler scripts/local/go2_video_stream" ; sleep 0.5
cd ~/supernav-go2/SuperNav
cat > ~/supernav-go2/run_video_loop.sh <<LOOP
#!/bin/bash
while true; do
  python3 -X faulthandler scripts/local/go2_video_stream.py --port 8793 --vbv-frames 3 $* 
  echo "\$(date '+%F %T') go2_video_stream exited (\$?), restarting in 1 s"
  sleep 1
done
LOOP
chmod +x ~/supernav-go2/run_video_loop.sh
nohup bash ~/supernav-go2/run_video_loop.sh >> ~/supernav-go2/web-logs/video.log 2>&1 &
