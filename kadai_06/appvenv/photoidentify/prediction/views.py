from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from io import BytesIO
import os

# モデルは起動時に1回だけ読み込む
model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16_weights_tf_dim_ordering_tf_kernels.h5')
model = VGG16(weights=model_path)

def predict(request):
  if request.method == 'GET':
    form = ImageUploadForm()
    return render(request, 'home.html', {'form': form})
  if request.method == 'POST':
    form = ImageUploadForm(request.POST, request.FILES)
    if form.is_valid():
      img_file = form.cleaned_data['image']
      img_file = BytesIO(img_file.read())
      img = load_img(img_file, target_size=(224,224))
      img_array = img_to_array(img)
      img_array = img_array.reshape((1, 224, 224, 3))
      img_array = preprocess_input(img_array)
      
      result = model.predict(img_array)
      top5 = decode_predictions(result, top=5)[0]
      results = []
      for i, (class_id, label, prob) in enumerate(top5):
        results.append({'rank': i + 1, 'label': label, 'prob': float(prob)})
      
      img_data = request.POST.get('img_data')
      return render(request, 'home.html', {'form':form, 'results':results, 'img_data': img_data})
    else:
      form = ImageUploadForm()
      return render(request, 'home.html', {'form': form})
      