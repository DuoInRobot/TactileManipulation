"""稳定放置 LeRobot v3 采集入口，在触觉硬件 Python 环境运行。"""
from lerobot_capture.record import main as record


if __name__=='__main__':
    record(placement=True)
