import os
<<<<<<< HEAD
=======
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
import h5py
import random
import re
import numpy as np
import multiprocessing

from sklearn.model_selection import train_test_split
<<<<<<< HEAD
from keras.utils import to_categorical
=======
from tensorflow.keras.utils import to_categorical
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
from tensorflow.keras.optimizers import legacy as legacy_optimizers

import keras
import keras.backend as K
#from keras.optimizers import SGD, Adam
from keras.models import Model
from keras.models import load_model
import keras.layers as KL
import tensorflow as tf
import keras.activations as KA

import uproot3
from tqdm import tqdm
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print("TF runtime config error:", e)
tf.debugging.set_log_device_placement(False)

###############################################################################################
# Class that stores information on how to load pixel maps from hdf5s.
###############################################################################################
class dataset():
    def __init__(self, config, files=None, run_info=True):
        self._props = []
        self._config = config


        if type(files[0]) is str:
            # Loop over each file and count the number of pixel maps present
            # Initialize lists to store all events' data
            all_files = []
            all_idxs = []
            all_labels = []
            all_pm_zx = []
            all_pm_zy = []
            all_pm = []
            all_nuE = []

            for fname in files or []:
                print(fname)
                #f = uproot3.open(fname)
                if fname.endswith('.root'):
                    print(f"Processing ROOT file: {fname}")
                    with uproot3.open(fname) as f:
                        edeptree = f['edep2D']
                        evttree=f['evt']
                        nubranch=evttree.array('FPFNeutrino')

                        num_samples = len(nubranch)
                        #batch_size=self._config.batch_size
                        #num_batches = num_samples//batch_size
                        #print(num_batches)

                        for j in range(num_samples):                            
                            ax0=[]
                            ax1=[]
                            pm=[]
                            lab=[]
                            nuE=[]

                            branch = 'evt_' + str(j) 
                            #h_2d_x = edeptree[branch+'/'+branch+'_tot_zx_vtx']
                            #h_2d_y = edeptree[branch+'/'+branch+'_tot_zy_vtx']
                            #counts_x, edges_x = h_2d_x.numpy()
                            #counts_y, edges_y = h_2d_y.numpy()
                            #new_counts_x = np.add.reduceat(np.add.reduceat(counts_x, np.arange(0, counts_x.shape[0], 25), axis=0), np.arange(0, counts_x.shape[1], 50), axis=1)
                            #new_counts_y = np.add.reduceat(np.add.reduceat(counts_y, np.arange(0, counts_y.shape[0], 25), axis=0), np.arange(0, counts_y.shape[1], 50), axis=1)
                            #ax0=np.array(new_counts_x)
                            #ax1=np.array(new_counts_y)
                            ax0.append(edeptree[branch+'/'+branch+'_tot_zx'].values)
                            ax1.append(edeptree[branch+'/'+branch+'_tot_zy'].values)
                            ax0=np.array(ax0) #shape 180,25
                            ax1=np.array(ax1) #shape 180,30
                            new_ax0 = np.zeros((ax1.shape))
                            new_ax0[:,:,:25]=ax0

                            if nubranch[j]['fNuIntType']==2:
                                if 'nue' in fname:
                                    lab.append(1) 
                                if 'numu' in fname:
                                    lab.append(2)
                                if 'nutau' in fname:
                                    lab.append(3)
                                #nue sample 1, numu sample 2, nutau sample 3
                            else:
                                lab.append(4)

                            nuE.append(nubranch[j]['fNuE']) 
                            pm.append(new_ax0)
                            pm.append(ax1)
                            pm=np.array(pm)
                            #print(pm.shape)
                            lab=np.array(lab)
                            #print(lab)
                            nuE=np.array(nuE)


                            # Append the data to internal lists
                            all_files.append(fname)
                            all_idxs.append(j)
                            all_labels.append(lab)
                            all_pm_zx.append(ax0)
                            all_pm_zy.append(ax1)
                            all_pm.append(pm)
                            all_nuE.append(nuE)

                            self._props.append({'file': f, 'idx': j, 'label': lab, 'pm_zx': ax0, 'pm_zy': ax1, 'pm': pm, 'nuE': nuE})
                            
                    # Define HDF5 file to store data
                    if 'nue' in fname: 
                        self.h5_file_path = 'h5/preprocessed_nutev_nue_data.h5'
                    elif 'numu' in fname:
                        self.h5_file_path = 'h5/preprocessed_nutev_numu_data.h5'
                    elif 'nutau' in fname:
                        self.h5_file_path = 'h5/preprocessed_nutev_nutau_data.h5'

                    self.h5_file = h5py.File(self.h5_file_path, 'w')  # Open in write mode

                    # Once all data has been collected, save to HDF5
                    self.save_events_to_h5(all_files, all_idxs, all_labels, all_pm_zx, all_pm_zy, all_pm, all_nuE)

                    self.h5_file.close()
                elif fname.endswith('.h5'):
                    print(f"Loading from HDF5 file: {fname}")
                    with h5py.File(fname, 'r') as h5_file:
                        files = h5_file['file'][:]
                        idxs = h5_file['idx'][:]
                        labels = h5_file['label'][:]
                        nuE = h5_file['nuE'][:]
                        pm_zx = h5_file['pm_zx'][:]
                        pm_zy = h5_file['pm_zy'][:]
                        pm = h5_file['pm_new_rebin'][:] #shape (2, 1, 60,30)

                        
                        ###############################
                        # if label need to be changed #
                        ###############################
                        # Change 'r' to 'r+'
                        # Uncommend code below
                        # for i in range(len(files)):
                        #   if labels[i] == 2 :
                        #       labels[i] = 4
                        # h5_file['label'][:]=labels
                        ###############################
                        # Otherwise, stay commented   #
                        ###############################
                        ###############################
                        # if pm need to be reshaped   #
                        ###############################
                        # Change 'r' to 'r+'
                        # Uncommend code below
                        #pm = h5_file['pm'][:]
                        #pm_new = h5_file['pm'][:]
                        #pm_new_rebin = np.empty((len(files), 2, 1, 60, 30)) 

                        #for i in range(len(files)):
                        #    for x in range(pm_new[i][0].shape[1]):
                        #        if x % 3 != 0:
                        #            pm_new[i][0][0][x, :] = 0
                        #    for y in range(pm_new[i][1].shape[1]):
                        #        if y % 3 != 1:
                        #            pm_new[i][1][0][y, :] = 0
                        #    pm_new_rebin[i][0]=pm_new[i][0][0].reshape(60, 3, 30).sum(axis=1)
                        #    pm_new_rebin[i][1]=pm_new[i][1][0].reshape(60, 3, 30).sum(axis=1)

                        #h5_file.create_dataset('pm_new', data=pm_new)
                        #h5_file.create_dataset('pm_new_rebin', data=pm_new_rebin)
                        ###############################
                        # Otherwise, stay commented   #
                        ###############################

                        for i in range(len(files)):
                            self._props.append({
                                'file': files[i], 
                                'idx': idxs[i],
                                'label': labels[i],
                                'pm_zx': pm_zx[i],
                                'pm_zy': pm_zy[i],
                                'pm': pm[i],
                                'nuE': nuE[i]
                                })

                else:
                    print(f"Unsupported file format: {fname}")

        elif type(files[0]) is dict:
            # if initialized with preset events
            self._props+=files

        else:
             print('input format not supported')

        n = len(self._props)
        self.ids = np.arange(n)
        print('Loaded '+str(n)+' events.')

    # Function to save all events to HDF5 file
    def save_events_to_h5(self, files, idxs, labels, pm_zx, pm_zy, pm, nuE):
        # Convert to numpy arrays for better HDF5 storage
        files = np.array(files, dtype=h5py.string_dtype())  # Store file names as strings
        idxs = np.array(idxs)
        labels = np.array(labels)
        pm_zx = np.array(pm_zx)
        pm_zy = np.array(pm_zy)
        pm = np.array(pm)
        nuE = np.array(nuE)

        # Save each dataset to the HDF5 file
        self.h5_file.create_dataset('file', data=files)
        self.h5_file.create_dataset('idx', data=idxs)
        self.h5_file.create_dataset('label', data=labels)
        self.h5_file.create_dataset('pm_zx', data=pm_zx)
        self.h5_file.create_dataset('pm_zy', data=pm_zy)
        self.h5_file.create_dataset('pm', data=pm)
        self.h5_file.create_dataset('nuE', data=nuE)
        self.h5_file.flush()  # Save changes to disk


    # split into two datasets of size frac and 1-frac
<<<<<<< HEAD
    def split(self, frac = 0.1):
        print('Splitting into '+str(1-frac)+' train and '+str(frac)+' eval...')
        train_1,eval_1 = train_test_split(self._props[0:50000], test_size=frac)
        train_2,eval_2 = train_test_split(self._props[50000:100000], test_size=frac)
        train_3,eval_3 = train_test_split(self._props[100000:150000], test_size=frac)
        

        train = train_1 + train_2 + train_3
        eval = eval_1 + eval_2 + eval_3

        return dataset(self._config, files=train), \
            dataset(self._config, files=eval)
=======
    def split(self, frac = 0.2):
        print('Splitting into '+str(1-frac)+' train and '+str(frac)+' eval...')
        
        # 根据类别数动态创建分组
        if self._config.num_classes == 3:
            class_groups = {0: [], 1: [], 2: []}  # NueCC, NumuCC, NC
        elif self._config.num_classes == 4:
            class_groups = {0: [], 1: [], 2: [], 3: []}  # NueCC, NumuCC, NC, NutauCC
    # 统计原始标签分布以便调试
        raw_label_counts = {}
    
        
        for i, prop in enumerate(self._props):
            raw_label = prop['label'][0] if isinstance(prop['label'], np.ndarray) else prop['label']
            raw_label_counts[raw_label] = raw_label_counts.get(raw_label, 0) + 1
            
            # 使用load_label_raw方法获取映射后的标签
            mapped_label = self.load_label_raw(prop)
            if mapped_label is not None:
                class_groups[mapped_label].append(prop)
        # 打印调试信息
        print("Raw label distribution:")
        for raw_label, count in sorted(raw_label_counts.items()):
            if raw_label == 1:
                print(f"  NueCC (raw label {raw_label}): {count} samples")
            elif raw_label == 2:
                print(f"  NumuCC (raw label {raw_label}): {count} samples")
            elif raw_label == 3:
                print(f"  NutauCC (raw label {raw_label}): {count} samples")
            elif raw_label == 4:
                print(f"  NC (raw label {raw_label}): {count} samples")
            else:
                print(f"  Unknown (raw label {raw_label}): {count} samples")
        
        print("\nMapped label distribution:")
        for label, props in class_groups.items():
            if self._config.num_classes == 3:
                class_names = ['NueCC', 'NumuCC', 'NC']
            elif self._config.num_classes == 4:
                class_names = ['NueCC', 'NumuCC', 'NC', 'NutauCC']
            print(f"  {class_names[label]} (mapped label {label}): {len(props)} samples")
                
        
        # 分层抽样，确保每个类别都有代表
        train_props = []
        eval_props = []
        
        for label, props in class_groups.items():
            if len(props) > 0:
                train_class, eval_class = train_test_split(props, test_size=frac, random_state=42)
                train_props.extend(train_class)
                eval_props.extend(eval_class)
        
        return dataset(self._config, files=train_props), \
               dataset(self._config, files=eval_props)

    def load_label_raw(self, prop):
        """返回映射后的标签用于权重计算"""
        lab = prop['label'][0] if isinstance(prop['label'], np.ndarray) else prop['label']
        
        if self._config.num_classes == 3:
            if lab == 1:
                return 0  # NueCC
            elif lab == 2:
                return 1  # NumuCC
            elif lab == 4:  # NC from any file
                return 2  # NC
            else:
                return None  # 忽略NutauCC
        elif self._config.num_classes == 4:
            if lab == 1:
                return 0  # NueCC
            elif lab == 2:
                return 1  # NumuCC
            elif lab == 4:  # NC from any file
                return 2  # NC
            elif lab == 3:
                return 3  # NutauCC
            else:
                return None
        
        return None
        
    def get_class_weights(self):
        """计算类别权重以平衡不均匀的数据 - 修正版本"""
        # 根据类别数动态创建计数字典
        if self._config.num_classes == 3:
            class_counts = {0: 0, 1: 0, 2: 0}
        elif self._config.num_classes == 4:
            class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # 统计每个映射后类别的样本数
        for prop in self._props:
            mapped_label = self.load_label_raw(prop)
            if mapped_label is not None:
                class_counts[mapped_label] += 1
        
        total_samples = sum(class_counts.values())
        num_classes = len(class_counts)
        
        # 计算权重：样本数少的类别权重高
        class_weights = {}
        for class_id, count in class_counts.items():
            if count > 0:
                class_weights[class_id] = total_samples / (num_classes * count)
            else:
                class_weights[class_id] = 1.0
        
        # # 给NutauCC更高的权重 
        # if 3 in class_weights:
        #     class_weights[3] *= 1.5  # 增加NutauCC的权重
<<<<<<< HEAD
        # print("Class weights:", class_weights)
        # return class_weights
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
=======

        print("Class weights:", class_weights)
        return class_weights
>>>>>>> 6ef1982 (change utils)

    def load_prop(self, i):
        return self._props[i]

    # load a pixel map from an hdf5
    def load_pm(self, i):
        pm_zx = self.load_prop(i)['pm_zx']
        pm_zy = self.load_prop(i)['pm_zy']
        pm = self.load_prop(i)['pm']
        return pm

    def load_label(self, i):
<<<<<<< HEAD
        lab = self.load_prop(i)['label']

        if lab == 1:
            lab = 0 #NuE CC
        elif lab == 2:
            lab = 1 #NuMu CC
        elif lab == 3:
            lab = 2 #NuTau CC
        else:
            lab = 3 #NC
 
        return lab

=======
        """加载单个样本的标签"""
        prop = self.load_prop(i)
        lab = prop['label'][0] if isinstance(prop['label'], np.ndarray) else prop['label']

        if self._config.num_classes == 3:
            # 3-class system: NueCC, NumuCC, NC (ignoring NutauCC)
            if lab == 1:
                return 0  # NueCC
            elif lab == 2:
                return 1  # NumuCC
            elif lab == 4:  # NC from any file
                return 2  # NC
            else:
                return None  # 忽略NutauCC (lab==3)
        elif self._config.num_classes == 4:
            # 4-class system: NueCC, NumuCC, NC, NutauCC
            if lab == 1:
                return 0  # NueCC
            elif lab == 2:
                return 1  # NumuCC
            elif lab == 4:  # NC from any file
                return 2  # NC
            elif lab == 3:
                return 3  # NutauCC
            else:
                return None
        
        return None
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)

###############################################################################################
# Generator for loading pixelmaps while training.
###############################################################################################
class data_generator(keras.utils.Sequence):
    def __init__(self, dataset, batch_size, num_classes=5, scale_dev=0):
        self.batch_size = batch_size
        self._dataset = dataset
        self.batch_size = batch_size
        self._dataset = dataset
        self.num_classes=num_classes
        self.ids = dataset.ids
        self.scale_dev = scale_dev
        np.random.shuffle(self.ids)

    def __len__(self):
        return self.ids.shape[0]//self.batch_size

    def on_epoch_end(self):
        np.random.shuffle(self.ids)

    def __getitem__(self, index):
        idx = self.ids[index*self.batch_size:(index+1)*self.batch_size]
<<<<<<< HEAD
        #print(f'Fetching batch {index} with indices {idx}')

=======
        
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
        pms = []
        lab = []

        for i in idx:
<<<<<<< HEAD
            if self.scale_dev:
                factor = np.random.normal(1, self.scale_dev)
                #pms.append(factor*self._dataset.load_pm(i))
                pm = factor * self._dataset.load_pm(i)
            else:
                #pms.append(self._dataset.load_pm(i))
                pm = self._dataset.load_pm(i)
            #pm = np.expand_dims(pm, axis=1)
            pms.append(pm)
            lab.append(self._dataset.load_label(i))

        pms=np.array(pms)
        #print(pms.shape)

        return pms, to_categorical(lab,num_classes=self.num_classes)
=======
            try:
                pm = self._dataset.load_pm(i)
                label = self._dataset.load_label(i)
                # 数据增强（如果需要）
                if self.scale_dev > 0:
                    scale_factor = np.random.normal(1.0, self.scale_dev)
                    pm = pm * scale_factor
                pms.append(pm)
                lab.append(label)
            except Exception as e:
                print(f"Error loading sample {i}: {e}")
                continue
        # 如果这个batch没有有效样本，返回空batch
        if len(pms) == 0:
            empty_pm = np.zeros((1, 2, 1, 60, 30))
            empty_lab = np.zeros((1, self.num_classes))
            return empty_pm, empty_lab
                
        pms = np.array(pms)
        lab = to_categorical(lab, num_classes=self.num_classes)
        return pms, lab

>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
###############################################################################################
# Add TQDMProgressBar
###############################################################################################
class TQDMProgressBar(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epochs_iterator = tqdm(total=self.params['epochs'], desc='Training Epochs', leave=False)

    def on_epoch_end(self, epoch, logs=None):
        self.epochs_iterator.close()

    def on_train_batch_end(self, batch, logs=None):
        self.epochs_iterator.update(1)
        self.epochs_iterator.set_postfix(loss=logs['loss'], acc=logs['acc'])

    def on_train_begin(self, logs=None):
        self.params['epochs'] = self.params.get('epochs', 1)
        self.epochs_iterator = tqdm(total=self.params['epochs'], desc='Training', leave=False)

    def on_train_end(self, logs=None):
        self.epochs_iterator.close()

###############################################################################################
# Contains the CVN model and functions for training and evaluating.
###############################################################################################
class model():
    def __init__(self, config):
        self._config = config

        # where to save the output
        
        if not os.path.exists(self._config.out_directory):
            os.makedirs(self._config.out_directory)

        # build the graph
        self.build()
        if self._config.modelfile:
            self.load_weights(self._config.modelfile)
        else:
            self.epoch = 0

    def build(self):
        assert self._config.model in ['cvnss', 'mobilenetv1', 'mobilenetv2', 'mobilenetv3', 'resnet18', 'resnet50', 'resnet101', 'me', 'cvnssSep']

        #input_pm = KL.Input(shape=(2, 1, 1500, 600), name='input')
        #input_pm = KL.Input(shape=(2, 1, 60, 12), name='input')
        #input_pm = KL.Input(shape=(2, 1, 20, 12), name='input')
        input_pm = KL.Input(shape=(2, 1, 60, 30), name='input')


        if self._config.normalize:
            input_pm = KL.Lambda(lambda x: self._config.norm_factor*x/tf.math.reduce_max(x,axis=1,keepdims=True), 
                               name='reduce')(input_pm)

        #joined = KL.Reshape((2, 1500, 600, 1), name='reshape_')(input_pm)
        #joined = KL.Reshape((2, 60, 12, 1), name='reshape_')(input_pm)
        #joined = KL.Reshape((2, 20, 12, 1), name='reshape_')(input_pm)
        joined = KL.Reshape((2, 60, 30, 1), name='reshape_')(input_pm)



        joined = KL.Lambda(lambda x: tf.unstack(x,axis=1), name='split')(joined)

        if self._config.model == 'cvnss':
            out = cvnss_graph(joined[0], joined[1], num_inception=self._config.num_inception)
        if self._config.model == 'cvnssSep':
            out = cvnssSep_graph(joined[0], joined[1], num_inception=self._config.num_inception)
        elif self._config.model == 'mobilenetv1':
            out = mobilenetv1_graph(joined[0], joined[1], alpha=self._config.alpha)
        elif self._config.model == 'mobilenetv2':
            out = mobilenetv2_graph(joined[0], joined[1], alpha=self._config.alpha)
        elif self._config.model == 'mobilenetv3':
            out = mobilenetv3_graph(joined[0], joined[1], alpha=self._config.alpha)
        elif self._config.model == 'resnet18':
            out = resnet_graph(joined[0], joined[1], 18)
        elif self._config.model == 'resnet50':
            out = resnet_graph(joined[0], joined[1], 50)
        elif self._config.model == 'resnet101':
            out = resnet_graph(joined[0], joined[1], 101)
        elif self._config.model == 'me':
            out = mynet_graph(joined[0], joined[1])

        probs = KL.Dense(self._config.num_classes,activation='softmax',name='out')(out)

        model = Model(inputs=input_pm, outputs=probs)

        self.keras_model = model

    # load weights from a file into the model
    def load_weights(self, path):
        print('Loading model weights from '+path+'...')
        self.keras_model.load_weights(path)
        m = re.search('(\d\d\d).h5', path)
        if m:
            self.epoch = int(m.group(1))
            print('Loaded weights at epoch '+str(self.epoch))
        else:
            self.epoch = 0
            print('No epoch specified. Ignoring...')

<<<<<<< HEAD
    # compile the keras model then fit
    def train(self, train_data, eval_data):
=======
    def train(self, train_data, eval_data):
        # 计算类别权重
        print("Calculating class weights...")
        class_weights = None
        if hasattr(self._config, 'use_class_weights') and self._config.use_class_weights:
            print("Calculating class weights...")
            class_weights = train_data.get_class_weights()
        else:
            print("Class weights disabled in config.")
        
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
        # Create a generator from the two datasets
        train_gen = data_generator(train_data, self._config.batch_size, num_classes=self._config.num_classes, scale_dev=self._config.scale_dev)
        # We ultimately care about performance on the unscaled set
        eval_gen  = data_generator(eval_data,  self._config.batch_size, num_classes=self._config.num_classes, scale_dev=0)

        if self._config.optimizer == 'SGD':
<<<<<<< HEAD
            #opt = SGD(lr=self._config.learning_rate, momentum=self._config.momentum, decay=self._config.decay_rate, nesterov=self._config.nesterov)
=======
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
            opt = legacy_optimizers.SGD(
                learning_rate=self._config.learning_rate,
                momentum=self._config.momentum,
                decay=self._config.decay_rate,
                nesterov=self._config.nesterov
            )
        elif self._config.optimizer == 'Adam':
<<<<<<< HEAD
            #opt = Adam(lr=self._config.learning_rate)
=======
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
            opt = legacy_optimizers.Adam(learning_rate=self._config.learning_rate)
        else:
            print('Optimizer not supported. Defaulting to SGD...')
            opt = legacy_optimizers.SGD(
                learning_rate=self._config.learning_rate,
                momentum=self._config.momentum,
                decay=self._config.decay_rate,
                nesterov=self._config.nesterov
            )

        self.keras_model.compile(loss='categorical_crossentropy', metrics=['acc'],optimizer=opt)
        callbacks = [keras.callbacks.ModelCheckpoint(os.path.join(self._config.out_directory, 
                                                     'weights_'+self._config.name+'_{epoch:03d}.h5'),
<<<<<<< HEAD
                                                     save_best_only=True, save_weights_only=True),
                     keras.callbacks.ModelCheckpoint(os.path.join(self._config.out_directory, 
                                                     'weights_'+self._config.name+'_{epoch:03d}.h5'),
                                                     period=self._config.checkpoint_period, save_weights_only=True),
                     keras.callbacks.ReduceLROnPlateau(factor=self._config.learning_rate_factor, verbose=1, 
                                                       patience=self._config.learning_rate_patience),
                     keras.callbacks.EarlyStopping(patience=self._config.early_stopping_patience, restore_best_weights=True)]#,
                     #TQDMProgressBar()]

        workers = multiprocessing.cpu_count()
        print('Starting training on '+str(workers)+' workers.')

        #config = tf.ConfigProto(device_count = {'GPU': 1}, log_device_placement=False, allow_soft_placement=False)
        #config.gpu_options.force_gpu_compatible = True  # 强制 GPU 兼容模式
        #config.gpu_options.allow_growth = True  # 动态分配 GPU 显存

        #session = tf.Session(config=config)
        
        self.keras_model.fit_generator(generator=train_gen,
                                       steps_per_epoch=self._config.train_iterations,
                                       validation_data=eval_gen,
                                       validation_steps=self._config.eval_iterations,
                                       epochs=500,
                                       callbacks=callbacks,
                                       verbose=1,
                                       workers=workers,
                                       max_queue_size=128,
                                       use_multiprocessing=True,
                                       initial_epoch=self.epoch)

=======
                                                     save_best_only=True, 
                                                     save_weights_only=True,
                                                     monitor='val_acc',
                                                     mode='max',
                                                     verbose=1),
                     keras.callbacks.ReduceLROnPlateau(factor=self._config.learning_rate_factor, verbose=1, 
                                                       patience=self._config.learning_rate_patience),
                     keras.callbacks.EarlyStopping(patience=self._config.early_stopping_patience, restore_best_weights=True)]

        workers = multiprocessing.cpu_count()
        workers = min(workers, 12) # don't use too many cores
        print('Starting training on '+str(workers)+' workers.')
        
        # 使用类别权重进行训练
        self.keras_model.fit(
            train_gen,
            steps_per_epoch=self._config.train_iterations,
            validation_data=eval_gen,
            validation_steps=self._config.eval_iterations,
            epochs=500,
            callbacks=callbacks,
            verbose=2,
            workers=workers,
            max_queue_size=128,
            use_multiprocessing=True,
            initial_epoch=self.epoch,
            class_weight=class_weights  # 添加这一行
        )
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)

    # Train, but also take a sherpa trial for optimizing
    def trialtrain(self, train_data, eval_data, trial, cb):
        # Create a generator from the two datasets
        train_gen = data_generator(train_data, trial.parameters['BatchSize'], num_classes=self._config.num_classes, scale_dev=trial.parameters['ScaleDev'])
        eval_gen  = data_generator(eval_data,  trial.parameters['BatchSize'], num_classes=self._config.num_classes, scale_dev=0)

        opt = SGD(lr=trial.parameters['LearningRate'], momentum=trial.parameters['Momentum'], decay=trial.parameters['DecayRate'], nesterov=trial.parameters['Nesterov'])

        self.keras_model.compile(loss='categorical_crossentropy', metrics=['acc'], optimizer=opt)

        workers = multiprocessing.cpu_count()
        print('Starting training on '+str(workers)+' workers.')

        self.keras_model.fit_generator(generator=train_gen,
                                       steps_per_epoch=self._config.train_iterations,
                                       validation_data=eval_gen,
                                       validation_steps=self._config.eval_iterations,
                                       epochs=self._config.epochs,
                                       callbacks=[cb],
                                       verbose=2,
                                       workers=workers,
                                       max_queue_size=128,
                                       use_multiprocessing=True,
                                       initial_epoch=self.epoch)

    # wrapper for doing model predictions
    def predict(self, pm):
        #pm = np.expand_dims(pm, axis=1)
        p = self.keras_model.predict(np.array([pm]))
        return p[0]

    # Change final activation to linear for salience maps
    def change_activation(self, pm=None):
        model = self.keras_model

        if pm is not None:
            p = model.predict(np.array([pm]))[0]
            print('Softmax Scores: ',p)

        print('Changing output activation to linear...')
        model.layers[-1].activation = KA.linear
        
        # need to do this otherwise keras won't actually change the graph
        model.save('temp_model.h5')
        newmodel = load_model('temp_model.h5', custom_objects={'my_hard_swish':my_hard_swish, 'my_relu6':my_relu6, 'tf':tf, 'relu6':relu6})

        if pm is not None:
            p = newmodel.predict(np.array([pm]))[0]
            print('Linear Scores: ',p)

        self.keras_model = newmodel

    def salience(self, pm, label):
        model = self.keras_model

        # Define iterating function
        loss = K.mean(model.output[:,label])
        inputs = model.inputs[0]
        grads = K.gradients(loss, inputs)[0]
        iterate = K.function([inputs, K.learning_phase()], [loss, grads])

        input_img_data = np.array([pm], dtype=np.float32)
        loss_value, grads_value = iterate([input_img_data,0])

        # Magnitude of gradient
        grads = np.abs(grads_value)

        # normalize to 0-1
        grads = (grads - np.min(grads)) / np.ptp(grads)

        return grads

###############################################################################################
#
# model definitions
#
###############################################################################################
 
###############################################################################################
# CVN Short-Simple
###############################################################################################

def convolve(x, filters, shape, strides=(1,1), activation='relu', padding='same', name='conv'):
    x = KL.Conv2D(filters, shape, activation=activation, strides=strides, padding=padding, name=name)(x)
    x = KL.BatchNormalization()(x)
    return x

def inception(x, name='Inception',num_filters=[16,32,96,128,32,64]):
    branch11 = convolve(x, num_filters[0], (1, 1), activation='relu', padding='same', name=name+'_branch11')
    branch11 = convolve(branch11, num_filters[1], (5, 5), activation='relu', padding='same', name=name+'_branch12')
    branch12 = convolve(x, num_filters[2], (1, 1), activation='relu', padding='same', name=name+'_branch21')
    branch12 = convolve(branch12, num_filters[3], (3, 3), activation='relu', padding='same', name=name+'_branch22')
    branch13 = KL.MaxPooling2D(pool_size=(3, 3), strides=(1, 1), padding='same', name=name+'_branch3mp')(x)
    branch13 = convolve(branch13, num_filters[4], (1, 1), padding='same', activation='relu', name=name+'_branch31')
    branch14 = convolve(x, num_filters[5], (1, 1), padding='same', activation='relu', name=name+'_branch32')
    
    x = KL.Concatenate(axis=-1, name=name+'_Concatenate')([branch11, branch12, branch13, branch14])
    return x

def cvnss_graph(input_x, input_y, num_inception=1):        
    def subnet(x,name):
        x = convolve(x, 64, (7, 7), activation='relu', strides=(2, 2), name=name + 'Conv1')
        x = KL.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name=name + 'Pool1')(x)
        x = convolve(x, 64, (1, 1), activation='relu', name=name + 'Conv2')
        x = convolve(x, 192, (3, 3), activation='relu', name=name + 'Conv3')
        x = KL.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name=name + 'Pool2')(x)
        
        for i in range(num_inception):
            x = inception(x, name=name + 'Inception' + str(i))
    
        x = KL.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name=name + 'Pool3')(x)
        return x

    x = subnet(input_x,'x')
    y = subnet(input_y,'y')
    
    merge = KL.Concatenate(axis=-1)([x, y])
    merge = inception(merge,name='mergeInception',num_filters=[48,128,192,384,128,384])
    merge = KL.GlobalAveragePooling2D()(merge)
    merge = KL.Dropout(0.4)(merge)
    
    return merge


###############################################################################################
# MobileNet v1
# Code adopted from:
# https://github.com/fchollet/deep-learning-models/blob/master/mobilenet.py
###############################################################################################

def relu6(x):
    return K.relu(x, max_value=6)

def _conv_block(inputs, filters, alpha, kernel=(3, 3), strides=(1, 1), block_id=1, name=''):
    """Adds an initial convolution layer (with batch normalization and relu6).
    # Arguments
        inputs: Input tensor of shape `(rows, cols, chans)`
            (with `channels_last` data format) or
            (chans, rows, cols) (with `channels_first` data format).
            It should have exactly 3 inputs channels,
            and width and height should be no smaller than 32.
            E.g. `(224, 224, 3)` would be one valid value.
        filters: Integer, the dimensionality of the output space
            (i.e. the number output of filters in the convolution).
        alpha: controls the width of the network.
            - If `alpha` < 1.0, proportionally decreases the number
                of filters in each layer.
            - If `alpha` > 1.0, proportionally increases the number
                of filters in each layer.
            - If `alpha` = 1, default number of filters from the paper
                 are used at each layer.
        kernel: An integer or tuple/list of 2 integers, specifying the
            width and height of the 2D convolution window.
            Can be a single integer to specify the same value for
            all spatial dimensions.
        strides: An integer or tuple/list of 2 integers,
            specifying the strides of the convolution along the width and height.
            Can be a single integer to specify the same value for
            all spatial dimensions.
            Specifying any stride value != 1 is incompatible with specifying
            any `dilation_rate` value != 1.
    # Input shape
        4D tensor with shape:
        `(samples, channels, rows, cols)` if data_format='channels_first'
        or 4D tensor with shape:
        `(samples, rows, cols, channels)` if data_format='channels_last'.
    # Output shape
        4D tensor with shape:
        `(samples, filters, new_rows, new_cols)` if data_format='channels_first'
        or 4D tensor with shape:
        `(samples, new_rows, new_cols, filters)` if data_format='channels_last'.
        `rows` and `cols` values might have changed due to stride.
    # Returns
        Output tensor of block.
    """
    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1
    filters = int(filters * alpha)
    x = KL.Conv2D(filters, kernel,
               padding='same',
               use_bias=False,
               strides=strides,
               name=name+'conv{}'.format(block_id))(inputs)
    x = KL.BatchNormalization(axis=channel_axis, name=name+'conv{}_bn'.format(block_id))(x)
    return KL.Activation(relu6, name=name+'conv{}_relu'.format(block_id))(x)

def _depthwise_conv_block(inputs, pointwise_conv_filters, alpha,
                          depth_multiplier=1, strides=(1, 1), block_id=1, name=''):
    """Adds a depthwise convolution block.
    A depthwise convolution block consists of a depthwise conv,
    batch normalization, relu6, pointwise convolution,
    batch normalization and relu6 activation.
    # Arguments
        inputs: Input tensor of shape `(rows, cols, chans)`
            (with `channels_last` data format) or
            (chans, rows, cols) (with `channels_first` data format).
        pointwise_conv_filters: Integer, the dimensionality of the output space
            (i.e. the number output of filters in the pointwise convolution).
        alpha: controls the width of the network.
            - If `alpha` < 1.0, proportionally decreases the number
                of filters in each layer.
            - If `alpha` > 1.0, proportionally increases the number
                of filters in each layer.
            - If `alpha` = 1, default number of filters from the paper
                 are used at each layer.
        depth_multiplier: The number of depthwise convolution output channels
            for each input channel.
            The total number of depthwise convolution output
            channels will be equal to `filters_in * depth_multiplier`.
        strides: An integer or tuple/list of 2 integers,
            specifying the strides of the convolution along the width and height.
            Can be a single integer to specify the same value for
            all spatial dimensions.
            Specifying any stride value != 1 is incompatible with specifying
            any `dilation_rate` value != 1.
        block_id: Integer, a unique identification designating the block number.
    # Input shape
        4D tensor with shape:
        `(batch, channels, rows, cols)` if data_format='channels_first'
        or 4D tensor with shape:
        `(batch, rows, cols, channels)` if data_format='channels_last'.
    # Output shape
        4D tensor with shape:
        `(batch, filters, new_rows, new_cols)` if data_format='channels_first'
        or 4D tensor with shape:
        `(batch, new_rows, new_cols, filters)` if data_format='channels_last'.
        `rows` and `cols` values might have changed due to stride.
    # Returns
        Output tensor of block.
    """
    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1
    pointwise_conv_filters = int(pointwise_conv_filters * alpha)
    # Depthwise
    x = KL.DepthwiseConv2D((3, 3),
                    padding='same',
                    depth_multiplier=depth_multiplier,
                    strides=strides,
                    use_bias=False,
                    name=name+'conv_dw_{}'.format(block_id))(inputs)
    x = KL.BatchNormalization(axis=channel_axis, name=name+'conv_dw_{}_bn'.format(block_id))(x)
    x = KL.Activation(relu6, name=name+'conv_dw_{}_relu'.format(block_id))(x)
    # Pointwise
    x = KL.Conv2D(pointwise_conv_filters, (1, 1),
                    padding='same',
                    use_bias=False,
                    strides=(1, 1),
                    name=name+'conv_pw_{}'.format(block_id))(x)
    x = KL.BatchNormalization(axis=channel_axis, name=name+'conv_pw_{}_bn'.format(block_id))(x)
    return KL.Activation(relu6, name=name+'conv_pw_{}_relu'.format(block_id))(x)

def mobilenetv1_graph(input_x, input_y, alpha=1.0, depth_multiplier=1):
    """MobileNetv1
    This function defines a MobileNetv1 architectures.
    # Arguments
        inputs: Inuput Tensor, e.g. an image
        alpha: Width Multiplier
        depth_multiplier: Resolution Multiplier
    # Returns
        five MobileNetv1 model stages.
    """

    def subnet(x, name):
        x = _conv_block(x, 32, alpha, strides=(2, 2), block_id=0, name=name)
        x = _depthwise_conv_block(x, 64, alpha, depth_multiplier, block_id=1, name=name)

        x = _depthwise_conv_block(x, 128, alpha, depth_multiplier, strides=(2, 2), block_id=2, name=name)
        x = _depthwise_conv_block(x, 128, alpha, depth_multiplier, block_id=3, name=name)

        x = _depthwise_conv_block(x, 256, alpha, depth_multiplier, strides=(2, 2), block_id=4, name=name)
        x = _depthwise_conv_block(x, 256, alpha, depth_multiplier, block_id=5, name=name)

        return x
    
    x = subnet(input_x,'x')
    y = subnet(input_y,'y')
    
    merge = KL.Concatenate(axis=-1)([x, y])

    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, strides=(2, 2), block_id=6, name='merge')
    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, block_id=7, name='merge')
    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, block_id=8, name='merge')
    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, block_id=9, name='merge')
    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, block_id=10, name='merge')
    merge = _depthwise_conv_block(merge, 512, alpha, depth_multiplier, block_id=11, name='merge')

    merge = _depthwise_conv_block(merge, 1024, alpha, depth_multiplier, strides=(2, 2), block_id=12, name='merge')
    merge = _depthwise_conv_block(merge, 1024, alpha, depth_multiplier, block_id=13, name='merge')

    merge = KL.GlobalAveragePooling2D()(merge)
    merge = KL.Dropout(0.4)(merge)
    merge = KL.Dense(1024,activation='relu')(merge)
    merge = KL.Dropout(0.4)(merge)

    return merge

###############################################################################################
# MobileNetV2 Graph
# Code adpated from:
# https://github.com/xiaochus/MobileNetV2/blob/master/mobilenet_v2.py
###############################################################################################

def _bottleneck(inputs, filters, kernel, t, s, r=False, alpha=1.0, block_id=1, name=''):
    """Bottleneck
    This function defines a basic bottleneck structure.
    # Arguments
        inputs: Tensor, input tensor of conv layer.
        filters: Integer, the dimensionality of the output space.
        kernel: An integer or tuple/list of 2 integers, specifying the
            width and height of the 2D convolution window.
        t: Integer, expansion factor.
            t is always applied to the input size.
        s: An integer or tuple/list of 2 integers,specifying the strides
            of the convolution along the width and height.Can be a single
            integer to specify the same value for all spatial dimensions.
        r: Boolean, Whether to use the residuals.
    # Returns
        Output tensor.
    """

    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1
    tchannel = K.int_shape(inputs)[channel_axis] * t
    filters = int(alpha * filters)

    x = _conv_block(inputs, tchannel, alpha, (1, 1), (1, 1),block_id=block_id, name=name)

    x = KL.DepthwiseConv2D(kernel,
                    strides=(s, s),
                    depth_multiplier=1,
                    padding='same',
                    name=name+'conv_dw_{}'.format(block_id))(x)
    x = KL.BatchNormalization(axis=channel_axis,name=name+'conv_dw_{}_bn'.format(block_id))(x)
    x = KL.Activation(relu6, name=name+'conv_dw_{}_relu'.format(block_id))(x)

    x = KL.Conv2D(filters,
                    (1, 1),
                    strides=(1, 1),
                    padding='same',
                    name=name+'conv_pw_{}'.format(block_id))(x)
    x = KL.BatchNormalization(axis=channel_axis, name=name+'conv_pw_{}_bn'.format(block_id))(x)

    if r:
        x = KL.add([x, inputs], name=name+'res{}'.format(block_id))
    return x


def _inverted_residual_block(inputs, filters, kernel, t, strides, n, alpha, block_id, name=''):
    """Inverted Residual Block
    This function defines a sequence of 1 or more identical layers.
    # Arguments
        inputs: Tensor, input tensor of conv layer.
        filters: Integer, the dimensionality of the output space.
        kernel: An integer or tuple/list of 2 integers, specifying the
            width and height of the 2D convolution window.
        t: Integer, expansion factor.
            t is always applied to the input size.
        s: An integer or tuple/list of 2 integers,specifying the strides
            of the convolution along the width and height.Can be a single
            integer to specify the same value for all spatial dimensions.
        n: Integer, layer repeat times.
    # Returns
        Output tensor.
    """

    x = _bottleneck(inputs, filters, kernel, t, strides, False, alpha, block_id, name=name)

    for i in range(1, n):
        block_id += 1
        x = _bottleneck(x, filters, kernel, t, 1, True, alpha, block_id, name=name)

    return x


def mobilenetv2_graph(input_x, input_y, alpha = 1.0):
    """MobileNetv2
    This function defines a MobileNetv2 architectures.
    # Arguments
        inputs: Inuput Tensor, e.g. an image
        alpha: Width Multiplier
    # Returns
        five MobileNetv2 model stages.
    """

    def subnet(x, name):
        x = _conv_block(x, 32, alpha, (3, 3), strides=(2, 2), block_id=0, name=name)
        x = _inverted_residual_block(x, 16,  (3, 3), t=1, strides=1, n=1, alpha=alpha, block_id=1, name=name)
        x = _inverted_residual_block(x, 24,  (3, 3), t=6, strides=2, n=2, alpha=alpha, block_id=2, name=name)
        x = _inverted_residual_block(x, 32,  (3, 3), t=6, strides=2, n=3, alpha=alpha, block_id=4, name=name)

        return x

    x = subnet(input_x,'x')
    y = subnet(input_y,'y')
    
    merge = KL.Concatenate(axis=-1)([x, y])
        
    merge = _inverted_residual_block(merge, 64,  (3, 3), t=6, strides=2, n=4, alpha=alpha, block_id=7, name='merge')
    merge = _inverted_residual_block(merge, 96,  (3, 3), t=6, strides=1, n=3, alpha=alpha, block_id=11, name='merge')
    merge = _inverted_residual_block(merge, 160, (3, 3), t=6, strides=2, n=3, alpha=alpha, block_id=14, name='merge')
    merge = _inverted_residual_block(merge, 320, (3, 3), t=6, strides=1, n=1, alpha=alpha, block_id=17, name='merge')
    merge = _conv_block(merge, 1280, alpha, (1, 1), strides=(1, 1), block_id=18, name='merge')

    merge = KL.GlobalAveragePooling2D()(merge)
    merge = KL.Dropout(0.4)(merge)

    return merge

###############################################################################################
# My attempt at writing a model
# Based heavily on mobilenet v2 and v3
###############################################################################################

def my_relu6(x):
    return K.relu(x, max_value=6)

def my_hard_swish(x):
    return x * K.relu(x + 3.0, max_value=6.0) / 6.0

def my_return_activation(x, nl):
    if nl == 'HS':
        x = KL.Activation(my_hard_swish)(x)
    if nl == 'RE':
        x = KL.Activation(my_relu6)(x)
    return x

def my_squeeze(inputs, ratio=16):
    input_channels = int(inputs.shape[-1])
    
    x = KL.GlobalAveragePooling2D()(inputs)
    x = KL.Dense(input_channels//ratio, activation='relu')(x)
    x = KL.Dense(input_channels, activation='hard_sigmoid')(x)
    x = KL.Reshape((1, 1, input_channels))(x)
    x = KL.Multiply()([inputs, x])
    
    return x

def my_conv_block(inputs, filters, kernel=(3, 3), strides=(1, 1), nl='RE'):
    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1

    x = KL.Conv2D(filters, kernel,
                  padding='same',
                  use_bias=False,
                  strides=strides)(inputs)
    x = KL.BatchNormalization(axis=channel_axis)(x)
    x = my_return_activation(x, nl)

    return x

def my_bottleneck(inputs, filters, kernel, t, s, squeeze, nl='RE'):
    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1
    #channels = K.int_shape(inputs)[channel_axis]
    channels = tf.keras.backend.int_shape(inputs)[channel_axis]
    tchannel = channels * t
    r = s == 1 and channels == filters

    x = my_conv_block(inputs, tchannel, (1, 1), (1, 1), nl)

    x = KL.DepthwiseConv2D(kernel,
                           strides=(s, s),
                           depth_multiplier=1,
                           padding='same')(x)
    x = KL.BatchNormalization(axis=channel_axis)(x)
    x = my_return_activation(x, nl)
    
    x = KL.Conv2D(filters,
                  (1, 1),
                  strides=(1, 1),
                  padding='same')(x)
    x = KL.BatchNormalization(axis=channel_axis)(x)

    if squeeze:
        x = my_squeeze(x)

    # Identity shortcut
    if r:
        x = KL.add([x, inputs])
    # Convolution shortcut
    else:
        shortcut = KL.Conv2D(filters,
                             (1, 1),
                             strides=(s, s),
                             padding='same')(inputs)
        shortcut = KL.BatchNormalization(axis=channel_axis)(shortcut)
        x = KL.add([x, shortcut])

    return x

def my_inverted_residual_block(inputs, filters, kernel, s, t, n, squeeze, nl):
    x = my_bottleneck(inputs, filters, kernel, t, s, squeeze, nl)

    for i in range(1, n):
        x = my_bottleneck(x, filters, kernel, t, 1, squeeze, nl)

    return x

def mynet_graph(input_x, input_y):
    def subnet(x):
        x = my_conv_block(x, 32, (5, 5), strides=(2, 2), nl='HS')
        x = my_inverted_residual_block(x, 16, (3, 3), s=1, t=2, n=1, squeeze=False, nl='RE')
        x = KL.AveragePooling2D(pool_size=2, padding='same')(x)
        x = my_inverted_residual_block(x, 24, (3, 3), s=1, t=6, n=2, squeeze=False, nl='RE')
        return x

    x = subnet(input_x)
    y = subnet(input_y)

    merge = KL.Maximum()([x, y])

    merge = KL.AveragePooling2D(pool_size=2, padding='same')(merge)
    merge = my_inverted_residual_block(merge, 32,  (3, 3), s=1, t=6, n=3, squeeze=False, nl='RE')
    merge = KL.AveragePooling2D(pool_size=2, padding='same')(merge)
    merge = my_inverted_residual_block(merge, 48,  (3, 3), s=1, t=6, n=4, squeeze=False,  nl='RE')
    merge = my_inverted_residual_block(merge, 64,  (3, 3), s=1, t=6, n=3, squeeze=True,  nl='HS')
    merge = KL.AveragePooling2D(pool_size=2, padding='same')(merge)
    merge = my_inverted_residual_block(merge, 96, (3, 3), s=1, t=6, n=3, squeeze=True,  nl='HS')
    merge = my_inverted_residual_block(merge, 160, (3, 3), s=1, t=6, n=1, squeeze=True,  nl='HS')

    merge = KL.GlobalAveragePooling2D()(merge)
    merge = KL.Dense(1024)(merge)
    merge = my_return_activation(merge, 'HS')
    merge = KL.Dropout(rate=0.3)(merge)

    return merge

###############################################################################################
# Resnet Graph
# Code adopted from:
# https://github.com/fchollet/deep-learning-models/blob/master/resnet50.py
###############################################################################################

def identity_block(input_tensor, kernel_size, filters, stage, block,
                   use_bias=True):
    """The identity_block is the block that has no conv layer at shortcut
    # Arguments
        input_tensor: input tensor
        kernel_size: default 3, the kernel size of middle conv layer at main path
        filters: list of integers, the nb_filters of 3 conv layer at main path
        stage: integer, current stage label, used for generating layer names
        block: 'a','b'..., current block label, used for generating layer names
        use_bias: Boolean. To use or not use a bias in conv layers.
    """
    nb_filter1, nb_filter2, nb_filter3 = filters
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = KL.Conv2D(nb_filter1, (1, 1), name=conv_name_base + '2a',
                  use_bias=use_bias)(input_tensor)
    x = KL.BatchNormalization(name=bn_name_base + '2a')(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(nb_filter2, (kernel_size, kernel_size), padding='same',
                  name=conv_name_base + '2b', use_bias=use_bias)(x)
    x = KL.BatchNormalization(name=bn_name_base + '2b')(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(nb_filter3, (1, 1), name=conv_name_base + '2c',
                  use_bias=use_bias)(x)
    x = KL.BatchNormalization(name=bn_name_base + '2c')(x)

    x = KL.Add()([x, input_tensor])
    x = KL.Activation('relu', name='res' + str(stage) + block + '_out')(x)
    return x


def conv_block(input_tensor, kernel_size, filters, stage, block,
               strides=(2, 2), use_bias=True):
    """conv_block is the block that has a conv layer at shortcut
    # Arguments
        input_tensor: input tensor
        kernel_size: default 3, the kernel size of middle conv layer at main path
        filters: list of integers, the nb_filters of 3 conv layer at main path
        stage: integer, current stage label, used for generating layer names
        block: 'a','b'..., current block label, used for generating layer names
        use_bias: Boolean. To use or not use a bias in conv layers.
    Note that from stage 3, the first conv layer at main path is with subsample=(2,2)
    And the shortcut should have subsample=(2,2) as well
    """
    nb_filter1, nb_filter2, nb_filter3 = filters
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = KL.Conv2D(nb_filter1, (1, 1), strides=strides,
                  name=conv_name_base + '2a', use_bias=use_bias)(input_tensor)
    x = KL.BatchNormalization(name=bn_name_base + '2a')(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(nb_filter2, (kernel_size, kernel_size), padding='same',
                  name=conv_name_base + '2b', use_bias=use_bias)(x)
    x = KL.BatchNormalization(name=bn_name_base + '2b')(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(nb_filter3, (1, 1), name=conv_name_base +
                  '2c', use_bias=use_bias)(x)
    x = KL.BatchNormalization(name=bn_name_base + '2c')(x)

    shortcut = KL.Conv2D(nb_filter3, (1, 1), strides=strides,
                         name=conv_name_base + '1', use_bias=use_bias)(input_tensor)
    shortcut = KL.BatchNormalization(name=bn_name_base + '1')(shortcut)

    x = KL.Add()([x, shortcut])
    x = KL.Activation('relu', name='res' + str(stage) + block + '_out')(x)
    return x


def resnet_graph(input_x, input_y, architecture):
    """Build a ResNet graph.
        architecture: Can be 18 or 50 or 101
        stage5: Boolean. If False, stage5 of the network is not created
    """
    def subnet(x, name):
        x = KL.ZeroPadding2D((3, 3))(x)
        x = KL.Conv2D(64, (7, 7), strides=(2, 2), name=name+'conv1', use_bias=True)(x)
        x = KL.BatchNormalization(name=name+'bn_conv1')(x)
        x = KL.Activation('relu')(x)
        x = KL.MaxPooling2D((3, 3), strides=(2, 2), padding="same")(x)

        return x

    x = subnet(input_x,'x')
    y = subnet(input_y,'y')
    
    merge = KL.Concatenate(axis=-1)([x, y])

    merge = conv_block(merge, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1))
    merge = identity_block(merge, 3, [64, 64, 256], stage=2, block='b')
    if architecture in [50,101]:
        merge = identity_block(merge, 3, [64, 64, 256], stage=2, block='c')

    merge = conv_block(merge, 3, [128, 128, 512], stage=3, block='a')
    merge = identity_block(merge, 3, [128, 128, 512], stage=3, block='b')
    if architecture in [50,101]:
        merge = identity_block(merge, 3, [128, 128, 512], stage=3, block='c')
        merge = identity_block(merge, 3, [128, 128, 512], stage=3, block='d')

    merge = conv_block(merge, 3, [256, 256, 1024], stage=4, block='a')
    block_count = {18: 1, 50: 5, 101: 22}[architecture]
    for i in range(block_count):
        merge = identity_block(merge, 3, [256, 256, 1024], stage=4, block=chr(98 + i))

    merge = conv_block(merge, 3, [512, 512, 2048], stage=5, block='a')
    merge = identity_block(merge, 3, [512, 512, 2048], stage=5, block='b')
    if architecture in [50,101]:
        merge = identity_block(merge, 3, [512, 512, 2048], stage=5, block='c')

    merge = KL.GlobalAveragePooling2D()(merge)
    merge = KL.Dropout(0.4)(merge)
    merge = KL.Dense(1024,activation='relu')(merge)
    merge = KL.Dropout(0.4)(merge)

    return merge

###############################################################################################
# SEResNets
# Adpated from
# https://raw.githubusercontent.com/titu1994/keras-squeeze-excite-network/master/se_resnet.py
###############################################################################################

def SEResNet18(input_x, input_y,
               width=1,
               bottleneck=False,
               weight_decay=1e-4):
    return _create_se_resnet(input_x, input_y,
                             depth=[2, 2, 2, 2],
                             width=width,
                             bottleneck=bottleneck,
                             weight_decay=weight_decay)

def SEResNet50(input_x, input_y,
               width=1,
               bottleneck=True,
               weight_decay=1e-4):
    return _create_se_resnet(input_x, input_y,
                             depth=[3, 4, 6, 3],
                             width=width,
                             bottleneck=bottleneck,
                             weight_decay=weight_decay)

def SEResNet34(input_shape=None,
               width=1,
               bottleneck=False,
               weight_decay=1e-4,
               include_top=True,
               weights=None,
               input_tensor=None,
               pooling=None,
               classes=1000):
    return SEResNet(input_shape,
                    depth=[3, 4, 6, 3],
                    width=width,
                    bottleneck=bottleneck,
                    weight_decay=weight_decay,
                    include_top=include_top,
                    weights=weights,
                    input_tensor=input_tensor,
                    pooling=pooling,
                    classes=classes)

def squeeze_excite_block(input, ratio=16):
    ''' Create a channel-wise squeeze-excite block
    Args:
        input: input tensor
        filters: number of output filters
    Returns: a keras tensor
    References
    -   [Squeeze and Excitation Networks](https://arxiv.org/abs/1709.01507)
    '''
    init = input
    channel_axis = 1 if K.image_data_format() == "channels_first" else -1
    filters = init._keras_shape[channel_axis]
    se_shape = (1, 1, filters)

    se = KL.GlobalAveragePooling2D()(init)
    se = KL.Reshape(se_shape)(se)
    se = KL.Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = KL.Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)

    if K.image_data_format() == 'channels_first':
        se = KL.Permute((3, 1, 2))(se)

    x = KL.multiply([init, se])
    return x

def _resnet_block(input, filters, k=1, strides=(1, 1)):
    ''' Adds a pre-activation resnet block without bottleneck layers

    Args:
        input: input tensor
        filters: number of output filters
        k: width factor
        strides: strides of the convolution layer

    Returns: a keras tensor
    '''
    init = input
    channel_axis = 1 if K.image_data_format() == "channels_first" else -1

    x = KL.BatchNormalization(axis=channel_axis)(input)
    x = KL.Activation('relu')(x)

    if strides != (1, 1) or init._keras_shape[channel_axis] != filters * k:
        init = KL.Conv2D(filters * k, (1, 1), padding='same', kernel_initializer='he_normal',
                      use_bias=False, strides=strides)(x)

    x = KL.Conv2D(filters * k, (3, 3), padding='same', kernel_initializer='he_normal',
               use_bias=False, strides=strides)(x)
    x = KL.BatchNormalization(axis=channel_axis)(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(filters * k, (3, 3), padding='same', kernel_initializer='he_normal',
               use_bias=False)(x)

    # squeeze and excite block
    x = squeeze_excite_block(x)

    m = KL.add([x, init])
    return m

def _resnet_bottleneck_block(input, filters, k=1, strides=(1, 1)):
    ''' Adds a pre-activation resnet block with bottleneck layers

    Args:
        input: input tensor
        filters: number of output filters
        k: width factor
        strides: strides of the convolution layer

    Returns: a keras tensor
    '''
    init = input
    channel_axis = 1 if K.image_data_format() == "channels_first" else -1
    bottleneck_expand = 4

    x = KL.BatchNormalization(axis=channel_axis)(input)
    x = KL.Activation('relu')(x)

    if strides != (1, 1) or init._keras_shape[channel_axis] != bottleneck_expand * filters * k:
        init = KL.Conv2D(bottleneck_expand * filters * k, (1, 1), padding='same', kernel_initializer='he_normal',
                      use_bias=False, strides=strides)(x)

    x = KL.Conv2D(filters * k, (1, 1), padding='same', kernel_initializer='he_normal',
               use_bias=False)(x)
    x = KL.BatchNormalization(axis=channel_axis)(x)
    x = KL.Activation('relu')(x)

    x = KL.Conv2D(filters * k, (3, 3), padding='same', kernel_initializer='he_normal',
               use_bias=False, strides=strides)(x)
    x = KL.BatchNormalization(axis=channel_axis)(x)
    x = KL.Activation('relu')(x)
    
    x = KL.Conv2D(bottleneck_expand * filters * k, (1, 1), padding='same', kernel_initializer='he_normal',
               use_bias=False)(x)

    # squeeze and excite block
    x = squeeze_excite_block(x)

    m = KL.add([x, init])
    return m
def _create_se_resnet(input_x, input_y, depth, width, bottleneck, weight_decay, filters=[64,128,256,512]):
    '''Creates a SE ResNet model with specified parameters
    Args:
        initial_conv_filters: number of features for the initial convolution
        include_top: Flag to include the last dense layer
        filters: number of filters per block, defined as a list.
            filters = [64, 128, 256, 512
        depth: number or layers in the each block, defined as a list.
            ResNet-50  = [3, 4, 6, 3]
            ResNet-101 = [3, 6, 23, 3]
            ResNet-152 = [3, 8, 36, 3]
        width: width multiplier for network (for Wide ResNet)
        bottleneck: adds a bottleneck conv to reduce computation
        weight_decay: weight_decay (l2 norm)
        pooling: Optional pooling mode for feature extraction
            when `include_top` is `False`.
            - `None` means that the output of the model will be
                the 4D tensor output of the
                last convolutional layer.
            - `avg` means that global average pooling
                will be applied to the output of the
                last convolutional layer, and thus
                the output of the model will be a 2D tensor.
            - `max` means that global max pooling will
                be applied.
    Returns: a Keras Model
    '''
    channel_axis = 1 if K.image_data_format() == 'channels_first' else -1
    N = list(depth)

    def subnet(x):
        # block 1 (initial conv block)
        x = KL.Conv2D(64, (7, 7), padding='same', use_bias=False, strides=(2, 2),
                   kernel_initializer='he_normal', kernel_regularizer=l2(weight_decay))(x)
        
        x = KL.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

        # block 2 (projection block)
        for i in range(N[0]):
            if bottleneck:
                x = _resnet_bottleneck_block(x, filters[0], width)
            else:
                x = _resnet_block(x, filters[0], width)

        return x

    x = subnet(input_x)
    y = subnet(input_y)
    
    merge = KL.Concatenate(axis=-1)([x, y])

    # block 3 - N
    for k in range(1, len(N)):
        if bottleneck:
            merge = _resnet_bottleneck_block(merge, filters[k], width, strides=(2, 2))
        else:
            merge = _resnet_block(merge, filters[k], width, strides=(2, 2))

        for i in range(N[k] - 1):
            if bottleneck:
                merge = _resnet_bottleneck_block(merge, filters[k], width)
            else:
                merge = _resnet_block(merge, filters[k], width)

    merge = KL.BatchNormalization(axis=channel_axis)(merge)
    merge = KL.Activation('relu')(merge)

    merge = KL.GlobalAveragePooling2D()(merge)

    return merge
