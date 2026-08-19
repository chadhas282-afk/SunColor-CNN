import cv2
cv2.setNumThreads(1)
import numpy as np
def build_model():
    prototxt = "models/colorization_deploy_v2.prototxt"
    caffemodel = "models/colorization_release_v2.caffemodel"
    pts_in_hull = "models/pts_in_hull.npy"
    net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    pts = np.load(pts_in_hull)
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
    return net
def preprocess_image(image_rgb):
    image_rgb = image_rgb.astype("float32") / 255.0
    image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    image_lab_rs = cv2.resize(image_lab, (224, 224))
    L = cv2.split(image_lab_rs)[0]
    L -= 50
    return L
def postprocess_image(net, L, original_rgb):
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (original_rgb.shape[1], original_rgb.shape[0]))
    L_original = cv2.split(cv2.cvtColor(original_rgb.astype("float32") / 255.0, cv2.COLOR_RGB2LAB))[0]
    colorized_lab = cv2.merge((L_original, ab[:, :, 0], ab[:, :, 1]))
    colorized_rgb = cv2.cvtColor(colorized_lab, cv2.COLOR_LAB2RGB)
    colorized_rgb = np.clip(colorized_rgb, 0, 1)
    colorized_rgb = (255 * colorized_rgb).astype("uint8")
    return colorized_rgb