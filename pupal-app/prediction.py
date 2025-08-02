from model import *
from data import *
import os
import sys
import skimage.transform as trans

model_weights_path = 'with_augm_1-04_model.h5'

if not os.path.exists(model_weights_path):
    print(f"Error: Model weights file not found at '{model_weights_path}'")
    print("Please download the model weights and place them in the 'pupal-app' directory.")
    sys.exit(1)

model = unet()
model.load_weights(model_weights_path)
target_size = (256,256)

def predict(img):
    # reshape and add batch dims
    img = trans.resize(img,target_size)
    img = np.reshape(img,img.shape+(1,))
    img = np.reshape(img,(1,)+img.shape)

    # prediction
    result = model.predict(img)

    return result
