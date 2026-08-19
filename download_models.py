import os
import urllib.request

def download_file(url, filepath):
    if not os.path.exists(filepath):
        print(f"Downloading {filepath}...")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        urllib.request.urlretrieve(url, filepath)
        print(f"Successfully downloaded {filepath}")
    else:
        print(f"{filepath} already exists.")

if __name__ == "__main__":
    prototxt_url = "https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt"
    caffemodel_url = "https://people.eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel"
    pts_url = "https://github.com/richzhang/colorization/raw/caffe/colorization/resources/pts_in_hull.npy"

    download_file(prototxt_url, "models/colorization_deploy_v2.prototxt")
    download_file(caffemodel_url, "models/colorization_release_v2.caffemodel")
    download_file(pts_url, "models/pts_in_hull.npy")
