# GSplat_franka

## Installation

1. **Create the environment**
   
   Set up a conda/mamba/micromamba environment for the project:
   ```bash
   micromamba create -n GSplat_franka_env python=3.10 -c conda-forge
   micromamba activate GSplat_franka_env
   ```

2. **Install part-level feature splatting**

   Clone the repository and install the required components for part-level feature splatting:
   ```bash
   git clone --recursive https://github.com/vuer-ai/feature-splatting-inria.git
   cd feature-splatting-inria
   git checkout roger/graspsplats_part

   # Install PyTorch and Torchvision with CUDA 11.8 support
   pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
   
   # Install CUDA Toolkit 11.8
   micromamba install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
   ```

   Next, set up the submodules and required dependencies:
   ```bash
   # Install diff-gaussian-rasterization submodule
   cd submodules/diff-gaussian-rasterization
   pip install -e .

   # Install simple-knn submodule
   cd ../..
   cd submodules/simple-knn
   pip install -e .

   # Install remaining requirements
   cd ../..
   pip install -r requirements.txt
   ```

   If any errors occur, try the following fixes:
   ```bash
   pip install numpy==1.23.5         # Downgrade to 'numpy<2' if there are compatibility issues
   pip install setuptools==69.5.1    # Resolves 'ImportError: cannot import name 'packaging' from 'pkg_resources''
   ```

3. **Install Grasp Pose Detection (GPD) (Optional)**

   To install GPD, first ensure OpenCV, Eigen, and PCL are properly set up by following the instructions in the [GPD installation guide](README.md). After that, build GPD as follows:
   ```bash
   cd gpd
   mkdir build && cd build
   cmake ..
   make -j8   # Utilize 8 cores to speed up the build process
   ```
    If you only want to see results of object query and tracking, there's no need to install this part.

4. **Install additional dependencies for grasping by query and visualization**

   Install the necessary Python packages for grasping by query and visualization:
   ```bash
   pip install viser==0.1.10 roboticstoolbox-python transforms3d 
   pip install panda_python   # Choose the version based on your Franka robot setup; any version works for UI-based runs
   ```

---

## Scene Data Collection and Processing

### Step 1: Capture Scene Data

1. **Update camera poses**
   
   Edit the shooting poses file with the joint angles for the camera positions you want to capture:
   ```bash
   GSplat_franka/data_collection/shooting_pose_tabletop.txt
   ```
   
   Add or modify the joint angle configurations (one per line) for the camera positions.

2. **Capture images**
   
   Run the data collection notebook to capture images from the specified poses:
   ```bash
   GSplat_franka/data_collection/wrist_cam_shoot.ipynb
   ```

### Step 2: Process the Captured Data

1. **Run Structure from Motion (SfM)**
   
   Process the captured images to estimate camera poses and create a sparse point cloud:
   ```bash
   GSplat_franka/sfm.ipynb
   ```

2. **Convert pose format and recenter**
   
   Convert the pose data to the correct format and recenter the coordinate system to the robot base:
   ```bash
   python GSplat_franka/pose_npz_2_json.py
   python GSplat_franka/recenter_colmap_to_base.py
   ```

### Step 3: Train the Gaussian Splatting Model

1. **Compute features and train the model**
   
   Compute object part features and perform feature splatting training:
   ```bash
   python feature-splatting-inria/compute_obj_part_feature.py -s scene_data/example_data
   python feature-splatting-inria/train.py -s scene_data/example_data -m outputs/example_data --iterations 3000 --feature_type "clip_part"
   ```
   
   **Note:** Increasing the number of iterations can improve reconstruction quality, but higher iteration counts are not required for successful grasping.




