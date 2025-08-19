# Tutorial: Neutrino Event Classification (Tensorflow)
This tutorial based on either the server @tau-neutrino.ps.uci.edu or @muon-neutrino.ps.uci.edu. The rest of this tutorial will use the tau server as example. For the tau server just change "tau" to "muon".

## Connect to Server
1. To connect the server, you must be on the UCI network. You can access the network with a VPN if you aren't on campus, info available here: https://www.oit.uci.edu/services/security/vpn/.

2. Contact maintainer of the server to get an account on the server such as you@tau-neutrino.ps.uci.edu, and an initial password.  

3. Connect to the server with your initial password:  ```$ssh you@tau-neutrino.ps.uci.edu```.

4. Change your initial password and follow prompts:  ```$passwd```.

* Note: Be sure your password is safe and correct. Your account will be locked when you input wrong password twice.  
You are not entitled to run at root or sudo.

## Deploy the repo to the server under your directory
1. You need to be able to access github from the server. You can generate a personal token in GitHub Settings -> Developer settings -> Personal access tokens -> Tokens (classic) -> Generate new token -> Generate new token (classic). Remember to copy and save the generated token because it will only be displayed once.

2. Your directory path on the server is /home/you/, init your remote repo.
```$ git clone url_to_repo```
where url_to_repo is ```https://github.com/zhongyiwu/classifier-tensorflow.git```, or that replacing "zhongyiwu" with your own username if you forked your own version (don't worry about that point if you're just starting though). You will be asked for your GitHub username and password. Your username should be your normal username, but the password should be the personal token you just generated. Now, this repo should appear as the directory "classifier-tensorflow". 

3. You can follow the same procedure to clone this repo to your local computer.

## Setup Environment
### Requirements
TensorFlow 2.x and Python 3.6 are required to run this tutorial. Load function is required to be used in tau-neutrino server in case that files are stored in the tau-neutrino server.

### Prepare the directories for H5 files (if applicable), models (weights), and plots
```
$ cd /home/you/classifier-tensorflow
$ mkdir h5
$ mkdir logs
$ mkdir plots
```

### Artifacts
```
-classifier-tensorflow
    \
    -README.md
    -default.conf
    -train.py
    -utils.py
    -h5 (if using ROOT files)
    -logs
    -plots
```

## Load Dataset (Preprocessing)
If the data are stored as ROOT files, you will need to convert the ROOT files to H5 files before training. First open "default.conf" and change the dataset path to where your root files are stored. You can make a directory for the output H5 files, then obtain the TH2 Histogram from ROOT files, and convert them to 2 channel numpy array (size match) by running the command:
```
$ python3.6 train.py -c default.conf load
```

Note: If the files store in the tau-neutrino server, preprocessing can be done there.

## Training
Training should be directly done on H5 files. For this tutorial we have a preprocessed dataset that you can use directly, whose directory has already been written in "default.conf". You can change the model type in "default.conf". Then use the command:
```
$ python3 train.py -c default.conf train > log_<name>.log 2>&1 &
```
where you can give the log file an arbitrary name by replacing <name> with other strings. The command already enables a detached session, so feel free to turn off your laptop

You can check the training status in the output log file or using the command ```tail -f logs_name.log```. Models will be saved in the "logs" directory.

## Loss
To check the accuracy and loss of the train, run the command:
```
$ python3 train.py -c default.conf loss
```

The loss curve will be saved in the "plots" directory.

## Prediction
Now that you have the models, you can use them to make predictions. You need to first uncommented the "modelfile" line in "default.conf" and then fill in the correct model file path and name. You are free to use any models, but the models with "best" are recommended when making predictions. Run the command:
```
$ python3 train.py -c default.conf predict > predict.log 2>&1 &
```

The prediction file is in HDF5 format saved in the same directory as your "train.py".

## Plots
To obtain the confusion matrix, PID distribution and Pur/Eff matrix, run the command:
```
python3 train.py -c default.conf plot
```

The plots will be saved in "plots" directory.

## Visualization
You can open the output plots using your own method or using jupyter notebook:

Locally, run ```$ ssh -L 8888:localhost:8889 you@tau-neutrino.ps.uci.edu```.

Remotely, run ```$ jupyter notebook --no-browser --port=8889```.

Copy the url to your browser. In your browser, change http://localhost:8889/ to http://localhost:8888/.