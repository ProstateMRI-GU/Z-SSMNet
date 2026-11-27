#  Copyright 2022 Diagnostic Image Analysis Group, Radboudumc, Nijmegen, The Netherlands
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import argparse
import json
import os
import glob
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union
import shutil
import numpy as np
import nibabel as nb

import SimpleITK as sitk
from picai_prep import MHA2nnUNetConverter
from picai_prep.data_utils import atomic_image_write
from picai_prep.examples.mha2nnunet.picai_archive import \
    generate_mha2nnunet_settings
from tqdm import tqdm

from z_ssmnet.splits.picai import nnunet_splits as picai_splits
from z_ssmnet.gen_json import generate_dataset_json,generate_split_json


"""
Script to prepare PI-CAI data into the nnUNet raw data format
For documentation, please see:
https://github.com/yuanyuan29/Z-SSMNet#prepare-data
"""

#This does the conversation of mha files and copies them to the right spot
#also generates dataset.json 
#and wants a splits.json file
#files are in /workdir/nnUNet_raw_data/Task2302_z-nnmnet/


#TODO:
#-own copy mechanism
#-own dataset.json creation file
#-own splits creation

def rename_index(directory, index_old, index_new):
    """
    Renaming so index 0001 becomes ADC instead of highb for example
    """
    pattern='*{:04d}.nii.gz'.format(index_old)
    end_new='{:04d}.nii.gz'.format(index_new)
    for pathAndFilename in glob.iglob(os.path.join(directory, pattern)):
        title, ext = os.path.splitext(os.path.basename(pathAndFilename))
        base_name=os.path.basename(pathAndFilename).split('_')
        new_name='_'.join(base_name[:1]+[end_new])
        os.rename(pathAndFilename, os.path.join(directory,new_name))

def fix_annotation(directory):
    """
    make annotations binary in certain folder
    """
    pattern='*.nii.gz'
    for pathAndFilename in glob.iglob(os.path.join(directory, pattern)):
        seg = sitk.ReadImage(pathAndFilename)
        seg=preprocess_picai_annotation(seg)
        sitk.WriteImage(seg,pathAndFilename)

def preprocess_picai_annotation(lbl: sitk.Image) -> sitk.Image:
    """Binarize the granular ISUP ≥ 2 annotations"""
    lbl_arr = sitk.GetArrayFromImage(lbl)

    # convert granular PI-CAI csPCa annotation to binary csPCa annotation
    lbl_arr = (lbl_arr >= 1).astype('uint8')

    # convert label back to SimpleITK
    lbl_new: sitk.Image = sitk.GetImageFromArray(lbl_arr)
    lbl_new.CopyInformation(lbl)
    return lbl_new


def prepare_data_semi_supervised(
    workdir: Union[Path, str] = "/workdir",
    inputdir: Union[Path, str] = "/input",
    zonal_mask_dir: str = "/zonal_mask",
    imagesdir: str = "images",
    labelsdir: str = "labels",
    spacing: Optional[Iterable[float]] = None,
    matrix_size: Optional[Iterable[int]] = None,
    preprocessing_kwargs: Optional[Dict[str, Any]] = None,
    splits: str = "picai_pub",
    task: str = "Task2302_z-nnmnet",
    removeslices: bool = False,
):

    # parse paths
    workdir = Path(workdir)
    inputdir = Path(inputdir)
    zonal_mask_dir = Path(zonal_mask_dir)
    imagesdir = Path(inputdir / imagesdir)
    labelsdir = Path(inputdir / labelsdir)
    imagesdir_Tr = Path(imagesdir / 'imagesTr')

    # relative paths
    nnUNet_raw_data_path = workdir / "nnUNet_raw_data"
    nnUNet_task_dir = nnUNet_raw_data_path / task
    nnUNet_dataset_json_path = nnUNet_task_dir / "dataset.json"
    nnUNet_splits_path = nnUNet_task_dir / "splits.json"

    nnUNet_task_dir.mkdir(parents=True, exist_ok=True)

    if removeslices:
        print('Copy data to work dir and remove slices with many zeros')
        #remove slices with many zeros due to registration
        #everything with more than 20% zeros are removed
        #based on hbv image
        #create folders
        (nnUNet_task_dir / 'imagesTr').mkdir(parents=True, exist_ok=True)
        (nnUNet_task_dir / 'labelsTr').mkdir(parents=True, exist_ok=True)
        (nnUNet_task_dir / 'zonal_mask').mkdir(parents=True, exist_ok=True)
        count = 0
        pathlist = [path.split('_')[0] for path in os.listdir(imagesdir_Tr)
                    if 'nii.gz' in path]
        pathlist = list(set(pathlist))
        count_removed_slices=0
        print('Removing slices with many zeros')
        for path in tqdm(pathlist):
            seg = nb.load(os.path.join(labelsdir,path + '.nii.gz'))
            seg_image = np.uint8(np.float32(seg.dataobj)).T
            #in_1:t2, in_2:adc, in_3:hbv/dwi
            #order for g2 1->T2, 2->hbv, 3->adc
            in_1 = nb.load(os.path.join(imagesdir_Tr,path + '_0001.nii.gz'))
            in_2 = nb.load(os.path.join(imagesdir_Tr,path + '_0003.nii.gz'))
            in_3 = nb.load(os.path.join(imagesdir_Tr,path + '_0002.nii.gz'))

            in_1_new = in_1.get_fdata().T
            in_2_new = in_2.get_fdata().T
            in_3_new = in_3.get_fdata().T

            if in_1_new.shape[-1] != 432:
                print("Wrong Dimension: {} ({})".format(os.path.join(imagesdir_Tr,
                                                                     path + '_0001.nii.gz'),
                                                        in_1_new.shape))
                continue


            #remove slices with many zeros due to registration
            #everything with more than 20% zeros are removed
            #based on hbv image
            mask_slice=(np.sum(in_3_new==0,axis=(1,2))/np.size(in_3_new[0])*100)<20
            num_slice_remove=np.sum(mask_slice==False)
            num_slice=in_1_new.shape[0]
            if num_slice_remove>num_slice//2:
                print('Warning: Too many slices ({:d} of {:d})'
                      'are removed for {} skipping'.format(num_slice_remove,num_slice,path))
                continue
            elif num_slice_remove>6:
                print('Warning: Many slices ({:d} of {:d})'
                      'are removed for {}'.format(num_slice_remove,num_slice,path))
            in_1_new=in_1_new[mask_slice]
            in_2_new=in_2_new[mask_slice]
            in_3_new=in_3_new[mask_slice]
            seg_image=seg_image[mask_slice]

            #load seg_zonal after potential continue as zonal mask
            #might not exist for this case
            seg_zonal = nb.load(os.path.join(zonal_mask_dir,path + '.nii.gz'))
            seg_zonal_image = np.asanyarray(seg_zonal.dataobj,dtype='uint8').T
            seg_zonal_image=seg_zonal_image[mask_slice]

            in_1_new = nb.Nifti1Image(in_1_new.T, in_1.affine, in_1.header)
            in_2_new = nb.Nifti1Image(in_2_new.T, in_2.affine, in_2.header)
            in_3_new = nb.Nifti1Image(in_3_new.T, in_3.affine, in_3.header)
            seg_image= nb.Nifti1Image(seg_image.T, seg.affine, seg.header)
            seg_zonal_image= nb.Nifti1Image(seg_zonal_image.T, seg_zonal.affine, seg_zonal.header)
            
            nb.save(in_1_new,os.path.join(nnUNet_task_dir / 'imagesTr',path + '_0000.nii.gz'))
            nb.save(in_2_new,os.path.join(nnUNet_task_dir / 'imagesTr',path + '_0001.nii.gz'))
            nb.save(in_3_new,os.path.join(nnUNet_task_dir / 'imagesTr',path + '_0002.nii.gz'))
            nb.save(seg_image,os.path.join(nnUNet_task_dir / 'labelsTr',path + '.nii.gz'))
            nb.save(seg_zonal_image,os.path.join(nnUNet_task_dir / 'zonal_mask',path + '.nii.gz'))
            count += 1
            count_removed_slices += num_slice_remove

        print(count)
        print(f'Total amount of slices removed: {count_removed_slices}')
    else:
        print("Copy data to workdir")
        #copy data over to raw dir
        #shutil.copy to update file creation date
        shutil.copytree(imagesdir_Tr, nnUNet_task_dir / 'imagesTr',dirs_exist_ok=True,
                        copy_function=shutil.copy)
        shutil.copytree(labelsdir, nnUNet_task_dir / 'labelsTr',dirs_exist_ok=True,
                        copy_function=shutil.copy)
        #zonal masks with potentially removed slices
        shutil.copytree(zonal_mask_dir, nnUNet_task_dir / 'zonal_mask',dirs_exist_ok=True,
                        copy_function=shutil.copy)
        #to start modalities with 0
        #rename t2: 1 -> 0 ;  adc 3-> 1
        #dwi can keep name
        rename_index(nnUNet_task_dir / 'imagesTr',1,0)
        rename_index(nnUNet_task_dir / 'imagesTr',3,1)


    #make annotation only 0,1
    fix_annotation(nnUNet_task_dir / 'labelsTr')


    #create dataset.json file
    generate_dataset_json(str(nnUNet_dataset_json_path),
                          nnUNet_task_dir / 'imagesTr',None,
                          dataset_description= "MRI scans from G2",
                          modalities=('T2W', 'CT', 'HBV'),
                          labels= {0: 'background', 1: 'lesion'},
                          dataset_release='1.0',
                          dataset_name='z-nnmnet',
                          task_name=task)

    if nnUNet_splits_path.exists():
        print(f"Found cross-validation splits at {nnUNet_splits_path}, skipping..")
    else:
        # save cross-validation splits to disk
        generate_split_json(str(nnUNet_splits_path),nnUNet_task_dir / 'imagesTr')
        print(f"Saved cross-validation splits to {nnUNet_splits_path}")


if __name__ == "__main__":
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=str, default=os.environ.get("workdir", "/workdir"),
                        help="Path to the working directory (default: /workdir, or the environment variable 'workdir')")
    parser.add_argument("--inputdir", type=str, default=os.environ.get("inputdir", "/input"),
                        help="Path to the input dataset (default: /input, or the environment variable 'inputdir')")
    parser.add_argument("--imagesdir", type=str, default="images",
                        help="Path to the images, relative to --inputdir (default: /input/images)")
    parser.add_argument("--labelsdir", type=str, default="labels",
                        help="Path to the labels, relative to --inputdir (root of labels) (default: /input/labels)")
    parser.add_argument("--spacing", type=float, nargs="+", required=False,
                        help="Spacing to preprocess images to. Default: keep as-is.")
    parser.add_argument("--matrix_size", type=int, nargs="+", required=False,
                        help="Matrix size to preprocess images to. Default: keep as-is.")
    parser.add_argument("--preprocessing_kwargs", type=str, required=False,
                        help='Preprocessing kwargs to pass to the MHA2nnUNetConverter. " + \
                            "E.g.: `{"crop_only": true}`. Must be valid json.')
    parser.add_argument("--splits", type=str, default="picai_pub",
                        help="Splits to save for cross-validation. Available: picai_pub, picai_pubpriv.")
    parser.add_argument("--task", type=str, default="Task2302_z-nnmnet",
                        help="Task name (default: Task2302_z-nnmnet)")
    try:
        args = parser.parse_args()
    except Exception as e:
        print(f"Parsing all arguments failed: {e}")
        print("Retrying with only the known arguments...")
        args, _ = parser.parse_known_args()

    prepare_data_semi_supervised(
        workdir=args.workdir,
        inputdir=args.inputdir,
        imagesdir=args.imagesdir,
        labelsdir=args.labelsdir,
        spacing=args.spacing,
        matrix_size=args.matrix_size,
        preprocessing_kwargs=args.preprocessing_kwargs,
        splits=args.splits,
        task=args.task,
    )
    print("Finished.")
