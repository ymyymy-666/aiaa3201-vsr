"""Video / frame IO helpers (OpenCV read, ffmpeg pipe write)."""
import os
import subprocess
import numpy as np
import cv2
import imageio_ffmpeg


def read_video(path, start_frame=0, num_frames=None, resize=None):
    cap = cv2.VideoCapture(path)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if resize is not None:
            frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
        frames.append(frame)
        if num_frames is not None and len(frames) >= num_frames:
            break
    cap.release()
    return frames


def write_video(frames, path, fps=10, crf=18):
    """frames: list/array of uint8 RGB HxW3."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames[0].shape[:2]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{w}x{h}', '-pix_fmt', 'rgb24', '-r', str(fps),
        '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', str(crf), '-preset', 'medium', '-movflags', '+faststart',
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    return path


def save_frames(frames, out_dir, prefix='frame', ext='png', quality=95):
    os.makedirs(out_dir, exist_ok=True)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in ('jpg', 'jpeg') else []
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(out_dir, f'{prefix}_{i:04d}.{ext}'),
                    cv2.cvtColor(f, cv2.COLOR_RGB2BGR), params)


def load_frames(frame_dir, pattern='frame'):
    names = sorted(n for n in os.listdir(frame_dir)
                   if n.startswith(pattern) and n.lower().endswith(('.png', '.jpg', '.jpeg')))
    return [cv2.cvtColor(cv2.imread(os.path.join(frame_dir, n)), cv2.COLOR_BGR2RGB)
            for n in names]
