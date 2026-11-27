import numpy as np
import scitool.misc.common_func as comfun
import nibabel as nb
import os
import joblib

num_proc=joblib.cpu_count()
num_proc=4

def convert_nii(res_find):
  filepath,filename=res_find
  print('Fixing {}'.format(filepath))
  img = nb.load(filepath)
  data = np.asanyarray(img.dataobj)  # Returns the raw data array if no scale factors, float64 if
  data[data>1]=1
  new_img = nb.Nifti1Image(data, img.affine, img.header)
  nb.save(new_img,filepath)


if 1==1:
  search_string='*.nii.gz'
  #set all labels to 1 for lesion
  basepath='/data/Python/Picai/ImageDataDevelop/test_data_g2/labelsTr'
  res_list_all=[i for i in
                list(comfun.find_in_subdir(basepath,search_string,filename_out=True))
                ]

  results = joblib.Parallel(n_jobs=num_proc)(
    joblib.delayed(convert_nii)(case)
    for case in res_list_all)

