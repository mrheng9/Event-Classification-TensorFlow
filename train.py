<<<<<<< HEAD
import utils
import configargparse
import os

=======
import utils as utils
import configargparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
import h5py
import numpy as np

#if True:
#    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#    import tensorflow as tf
#    CONFIG = tf.ConfigProto(device_count = {'GPU': 1}, log_device_placement=False, allow_soft_placement=False)
#    #CONFIG = tf.compat.v1.ConfigProto(device_count = {'GPU': 1}, log_device_placement=False, allow_soft_placement=False)
#    CONFIG.gpu_options.allow_growth = True # Prevents tf from grabbing all gpu memory.
#    sess = tf.Session(config=CONFIG)
#    #sess = tf.compat.v1.Session(config=CONFIG)
#    from keras import backend as K
#    K.set_session(sess)
#else:
#    print("Using Theano")
#    os.environ['THEANO_FLAGS'] = 'floatX=float32,device=cuda0,gpuarray.preallocate=1'

if __name__ == '__main__':

    parser = configargparse.ArgumentParser(description='Train with h5s!')
    parser.add_argument('command',metavar='<command>',help='Command to execute: train, predict, etc')
    parser.add_argument('-c', required=True, is_config_file=True, help='config file path')

    parser.add_argument('--modelfile', default=None)
    
    parser.add_argument('--name')
    
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--test_size', type=float)
    
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--train_iterations', type=int)
    parser.add_argument('--eval_iterations', type=int)
    
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--norm_factor', type=float)
    parser.add_argument('--scale_dev', type=float)
    
    parser.add_argument('--dataset')
    parser.add_argument('--cosmic_fraction',type=float)
    parser.add_argument('--remove_tau',action='store_true')
    
    parser.add_argument('--model')
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--num_inception', type=int)
    
    parser.add_argument('--optimizer')
    parser.add_argument('--learning_rate', type=float)
    parser.add_argument('--decay_rate', type=float)
    parser.add_argument('--momentum', type=float)
    parser.add_argument('--nesterov', action='store_true')
    
    parser.add_argument('--learning_rate_factor', type=float)
    parser.add_argument('--learning_rate_patience', type=int)
    parser.add_argument('--early_stopping_patience', type=int)
    parser.add_argument('--checkpoint_period', type=int)

    parser.add_argument('--out_directory')
<<<<<<< HEAD
=======
    parser.add_argument('--prediction_directory')
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
    
    parser.add_argument('--map_location')
    parser.add_argument('--lab_location')
    
    parser.add_argument('--num_classes', type=int)
<<<<<<< HEAD
=======
    parser.add_argument('--use_class_weights', action='store_true')
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
    config = parser.parse_args()

    parser.print_values()

<<<<<<< HEAD
   
    # Train the model
    if config.command == 'train':
        print('Create a dataset...')
        print(config.dataset)
        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
        print(files)
        dataset = utils.dataset(config, files, run_info=False)
        train, test = dataset.split(frac = config.test_size)

        model = utils.model(config)
        
        model.train(train, test)

        #model.keras_model.save_weights(os.path.join(config.out_directory,
        #                                'weights_'+config.name+'_best.h5'))
        model.keras_model.save(os.path.join(config.out_directory, 
            'weights_'+config.name+'_best.h5'))
  
    elif config.command == 'load':
        print('Create a dataset...')
        print(config.dataset)
        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
        print(files)
        dataset = utils.dataset(config, files, run_info=False)

        train, test = dataset.split(frac = config.test_size)


    # Make some predictions
    elif config.command == 'predict':
        import time

        print('Create a dataset...')
        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
        dataset = utils.dataset(config, files)
        train, test = dataset.split(frac = config.test_size)

        print('Loading the model...')
        model = utils.model(config)

        
        files = []
        idxs = []

        probs = []
        labels = []
        
        t0 = time.time()

        for n,i in enumerate(test.ids):
            if n % 50 == 0:
                print(str(n)+' events processed in '+str(time.time()-t0))

            prop = test.load_prop(i)
            files.append(prop['file'])
            idxs.append(prop['idx'])

            pm = test.load_pm(i)

            probs.append(model.predict(pm))
            labels.append(test.load_label(i))

        # Save in a file for later plotting
        dt = h5py.string_dtype(encoding='utf-8', length=85)
        hf = h5py.File('predictions_'+config.name+'.h5','w')
        hf.create_dataset('files',data=np.array(files, dtype=dt), compression='gzip')
        hf.create_dataset('idxs',data=idxs, compression='gzip')
        hf.create_dataset('probs',data=probs, compression='gzip')
        hf.create_dataset('labels',data=labels, compression='gzip')
        hf.close()

    # Use predictions file to make plots
    elif config.command == 'plot':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt

        from mpl_toolkits.axes_grid1 import make_axes_locatable
        from sklearn.metrics import confusion_matrix
        from sklearn.metrics import f1_score

        if not os.path.exists('plots/'):
            os.makedirs('plots/')

        hf = h5py.File('predictions_'+config.name+'.h5','r')
        
        prob = hf['probs'][:]
        raw_trueid = hf['labels'][:]
        files = hf['files'][:]

        print(prob.shape)

        probs = []
        trueid = []
        weight = []

        for i in range(len(files)): 
            if 'numu' in files[i].decode('utf-8'):
                #weight[i]=131
                for _ in range(131):
                    probs.append(prob[i])
                    trueid.append(raw_trueid[i])
            elif 'nue' in files[i].decode('utf-8'):
                #weight[i]=23.5
                for _ in range(24):
                    probs.append(prob[i])
                    trueid.append(raw_trueid[i])
            else:
                #weight[i]=1
                probs.append(prob[i])
                trueid.append(raw_trueid[i])

        probs = np.array(probs)
        trueid = np.array(trueid)
        
        #probs = hf['probs'][:]
        #trueid = hf['labels'][:]

        #probs = np.delete(probs,2, axis=1)

        hf.close()

        print(probs.shape)
        print(probs)

        nuecc = probs[:,0]
        nuecc_of_nuecc = nuecc[trueid==0]
        nuecc_of_numucc = nuecc[trueid==1]
        nuecc_of_nutaucc = nuecc[trueid==2]
        nuecc_of_nc  = nuecc[trueid==3]

        numucc = probs[:,1]
        numucc_of_nuecc = numucc[trueid==0]
        numucc_of_numucc = numucc[trueid==1]
        numucc_of_nutaucc = numucc[trueid==2]
        numucc_of_nc  = numucc[trueid==3]

        nutaucc = probs[:,2]
        nutaucc_of_nuecc = nutaucc[trueid==0]
        nutaucc_of_numucc = nutaucc[trueid==1]
        nutaucc_of_nutaucc = nutaucc[trueid==2]
        nutaucc_of_nc  = nutaucc[trueid==3]

        nc = probs[:,3]
        nc_of_nuecc = nc[trueid==0]
        nc_of_numucc = nc[trueid==1]
        nc_of_nutaucc = nc[trueid==2]
        nc_of_nc  = nc[trueid==3]


        pred = np.argmax(probs, axis=1)

        conf = confusion_matrix(trueid,pred)

        f1 = f1_score(trueid, pred, labels=range(config.num_classes), average='weighted')
        print('F1 Harmonic: '+str(f1))

        # Labels to use for figure axes
        figlabels = ['NueCC', 'NumuCC', 'NutauCC', 'NC']

        # Sample
        plt.hist([trueid, pred], bins=4, range=(0,4), histtype='step', color=['blue', 'red'], label=['True', 'Predicted'])
        #plt.yscale('log')
        plt.xlabel('Label')
        plt.ylabel('Events')

        handles, labels = plt.gca().get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        plt.legend(loc='upper right', handles=handles, labels=labels)

        plt.gca().set_xticks([0.5,1.5, 2.5, 3.5])
        plt.gca().set_xticklabels(figlabels, ha='center')

        plt.savefig('plots/sample_pred_'+config.name+'.png')
        plt.close()

        print('TrueID: NueCC: ' + str(np.count_nonzero(trueid==0)) + ', NumuCC: ' + str(np.count_nonzero(trueid==1)) + ', NutauCC: ' + str(np.count_nonzero(trueid==2)) + ', NC: ' + str(np.count_nonzero(trueid==3)))
        print('Pred: NueCC: ' + str(np.count_nonzero(pred==0)) + ', NumuCC: ' + str(np.count_nonzero(pred==1)) + ', NutauCC: ' + str(np.count_nonzero(pred==2)) + ', NC: ' + str(np.count_nonzero(pred==3)))

        # nuecc pid
        f1, ax1 = plt.subplots(2, sharex=True)
        f1.subplots_adjust(hspace=0)

        #new_nuecc_of_nuecc = np.repeat(nuecc_of_nuecc,5) #for debug use

        nnuecc, bins, _ = ax1[0].hist([nuecc_of_nuecc, nuecc_of_numucc, nuecc_of_nutaucc, nuecc_of_nc], bins=100, range=(0,1), histtype='step', color=['blue','pink','purple','red'], label=['True NueCC', 'True NumuCC', 'True NutauCC', 'True NC'])
        #new_nnuecc, bins, _ = ax1[0].hist([new_nuecc_of_nuecc, nuecc_of_numucc, nuecc_of_nutaucc, nuecc_of_nc], bins=100, range=(0,1), histtype='step', color=['blue','pink','purple','red'], label=['True NueCC', 'True NumuCC', 'True NutauCC', 'True NC'])

        ax1[0].set_ylabel('Events')
        #ax1[0].set_yscale('log')

        handles, labels = ax1[0].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax1[0].legend(loc='upper center', handles=handles, labels=labels)

        # FOM
        nueccsel = nnuecc[0][::-1].cumsum()[::-1]
        totsel = np.sum(nnuecc, axis=0)[::-1].cumsum()[::-1]
        nuecceff = nueccsel/nnuecc[0].sum()
        nueccpur = nueccsel/totsel
        nueccfom = nuecceff*nueccpur
        
        nueccsel_of_nueccpid  =nnuecc[0][::-1].cumsum()[::-1]
        numuccsel_of_nueccpid = nnuecc[1][::-1].cumsum()[::-1]
        nutauccsel_of_nueccpid = nnuecc[2][::-1].cumsum()[::-1]
        ncsel_of_nueccpid = nnuecc[3][::-1].cumsum()[::-1]
        nueccpur_of_nueccpid = nueccsel_of_nueccpid/totsel
        numuccpur_of_nueccpid = numuccsel_of_nueccpid/totsel
        nutauccpur_of_nueccpid = nutauccsel_of_nueccpid/totsel
        ncpur_of_nueccpid = ncsel_of_nueccpid/totsel
        nuecceff_of_nueccpid = nueccsel_of_nueccpid/nnuecc[0].sum()
        numucceff_of_nueccpid = numuccsel_of_nueccpid/nnuecc[1].sum()
        nutaucceff_of_nueccpid = nutauccsel_of_nueccpid/nnuecc[2].sum()
        nceff_of_nueccpid = ncsel_of_nueccpid/nnuecc[3].sum()

        nueccbin = np.argmax(nueccfom)
        print('NueCC FOM: ',nueccfom[nueccbin],' at ',nueccbin/100)
        print('NueCC Pur: ',nueccpur[nueccbin])
        print('NueCC Eff: ',nuecceff[nueccbin])

        print(str(nueccbin/100)+' & '+str(nuecceff[nueccbin])+' & '+str(nueccpur[nueccbin])+' & '+str(nueccfom[nueccbin]))

        print('Best FOM Bin: (NueCCPID) ' + str(nueccbin/100) + ', Nuecc Sel: ' + str(nueccsel_of_nueccpid[nueccbin]) + ', Numucc Sel: ' + str(numuccsel_of_nueccpid[nueccbin]) + ', Nutaucc Sel: ' + str(nutauccsel_of_nueccpid[nueccbin]) + ', NC Sel: ' + str(ncsel_of_nueccpid[nueccbin]))
        print('Best FOM Bin: (NueCCPID) ' + str(nueccbin/100) + ', Nuecc Eff: ' + str(nuecceff_of_nueccpid[nueccbin]) + ', Numucc Eff: ' + str(numucceff_of_nueccpid[nueccbin]) + ', Nutaucc Eff: ' + str(nutaucceff_of_nueccpid[nueccbin]) + ', NC Eff: ' + str(nceff_of_nueccpid[nueccbin]))
        print('Best FOM Bin: (NueCCPID) ' + str(nueccbin/100) + ', Nuecc Pur: ' + str(nueccpur_of_nueccpid[nueccbin]) + ', Numucc Pur: ' + str(numuccpur_of_nueccpid[nueccbin]) + ', Nutaucc Pur: ' + str(nutauccpur_of_nueccpid[nueccbin]) + ', NC Pur: ' + str(ncpur_of_nueccpid[nueccbin]))


        ax1[1].hist([bins[:-1],bins[:-1],bins[:-1]], bins, weights=[nuecceff,nueccpur,nueccfom], histtype='step', color=['red','blue','green'], label=['Eff','Pur','FOM'])
        ax1[1].set_ylim(0,1.1)
        ax1[1].set_ylabel('FOM')
        ax1[1].set_xlabel('NueCC PID')

        handles, labels = ax1[1].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax1[1].legend(loc='lower center', handles=handles, labels=labels)
        
        plt.savefig('plots/nuecc_pid_'+config.name+'.png')
        plt.close()

      # numucc pid
        f2, ax2 = plt.subplots(2, sharex=True)
        f2.subplots_adjust(hspace=0)

        nnumucc, bins, _ = ax2[0].hist([numucc_of_nuecc, numucc_of_numucc, numucc_of_nutaucc, numucc_of_nc], bins=100, range=(0,1), histtype='step', color=['blue','pink','purple','red'], label=['True NueCC', 'True NumuCC', 'True NutauCC', 'True NC'])
        ax2[0].set_ylabel('Events')

        handles, labels = ax2[0].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax2[0].legend(loc='upper center', handles=handles, labels=labels)

        # FOM
        numuccsel = nnumucc[1][::-1].cumsum()[::-1]
        totsel = np.sum(nnumucc, axis=0)[::-1].cumsum()[::-1]
        numucceff = numuccsel/nnumucc[1].sum()
        numuccpur = numuccsel/totsel
        numuccfom = numucceff*numuccpur

        nueccsel_of_numuccpid  =nnumucc[0][::-1].cumsum()[::-1]
        numuccsel_of_numuccpid = nnumucc[1][::-1].cumsum()[::-1]
        nutauccsel_of_numuccpid = nnumucc[2][::-1].cumsum()[::-1]
        ncsel_of_numuccpid = nnumucc[3][::-1].cumsum()[::-1]
        nueccpur_of_numuccpid = nueccsel_of_numuccpid/totsel
        numuccpur_of_numuccpid = numuccsel_of_numuccpid/totsel
        nutauccpur_of_numuccpid = nutauccsel_of_numuccpid/totsel
        ncpur_of_numuccpid = ncsel_of_numuccpid/totsel
        nuecceff_of_numuccpid = nueccsel_of_numuccpid/nnumucc[0].sum()
        numucceff_of_numuccpid = numuccsel_of_numuccpid/nnumucc[1].sum()
        nutaucceff_of_numuccpid = nutauccsel_of_numuccpid/nnumucc[2].sum()
        nceff_of_numuccpid = ncsel_of_numuccpid/nnumucc[3].sum()

        
        numuccbin = np.argmax(numuccfom)
        print('numucc FOM: ',numuccfom[numuccbin],' at ',numuccbin/100)
        print('numucc Pur: ',numuccpur[numuccbin])
        print('numucc Eff: ',numucceff[numuccbin])

        print(str(numuccbin/100)+' & '+str(numucceff[numuccbin])+' & '+str(numuccpur[numuccbin])+' & '+str(numuccfom[numuccbin]))

        print('Best FOM Bin: (NumuCCPID) ' + str(numuccbin/100) + ', Nuecc Sel: ' + str(nueccsel_of_numuccpid[numuccbin]) + ', Numucc Sel: ' + str(numuccsel_of_numuccpid[numuccbin]) + ', Nutaucc Sel: ' + str(nutauccsel_of_numuccpid[numuccbin]) + ', NC Sel: ' + str(ncsel_of_numuccpid[numuccbin]))
        print('Best FOM Bin: (NumuCCPID) ' + str(numuccbin/100) + ', Nuecc Eff: ' + str(nuecceff_of_numuccpid[numuccbin]) + ', Numucc Eff: ' + str(numucceff_of_numuccpid[numuccbin]) + ', Nutaucc Eff: ' + str(nutaucceff_of_numuccpid[numuccbin]) + ', NC Eff: ' + str(nceff_of_numuccpid[numuccbin]))
        print('Best FOM Bin: (NumuCCPID) ' + str(numuccbin/100) + ', Nuecc Pur: ' + str(nueccpur_of_numuccpid[numuccbin]) + ', Numucc Pur: ' + str(numuccpur_of_numuccpid[numuccbin]) + ', Nutaucc Pur: ' + str(nutauccpur_of_numuccpid[numuccbin]) + ', NC Pur: ' + str(ncpur_of_numuccpid[numuccbin]))


        ax2[1].hist([bins[:-1],bins[:-1],bins[:-1]], bins, weights=[numucceff,numuccpur,numuccfom], histtype='step', color=['red','blue','green'], label=['Eff','Pur','FOM'])
        ax2[1].set_ylim(0,1.1)
        ax2[1].set_ylabel('FOM')
        ax2[1].set_xlabel('NumuCC PID')

        handles, labels = ax2[1].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax2[1].legend(loc='lower center', handles=handles, labels=labels)
        
        plt.savefig('plots/numucc_pid_'+config.name+'.png')
        plt.close()

      # nutaucc pid
        f3, ax3 = plt.subplots(2, sharex=True)
        f3.subplots_adjust(hspace=0)

        nnutaucc, bins, _ = ax3[0].hist([nutaucc_of_nuecc, nutaucc_of_numucc, nutaucc_of_nutaucc, nutaucc_of_nc], bins=100, range=(0,1), histtype='step', color=['blue','pink','purple','red'], label=['True NueCC', 'True NumuCC', 'True NutauCC', 'True NC'])
        ax3[0].set_yscale('log')
        ax3[0].set_ylabel('Events')

        handles, labels = ax3[0].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax3[0].legend(loc='upper center', handles=handles, labels=labels)

        # FOM
        nutauccsel = nnutaucc[2][::-1].cumsum()[::-1]
        totsel = np.sum(nnutaucc, axis=0)[::-1].cumsum()[::-1]
        nutaucceff = nutauccsel/nnutaucc[2].sum()
        nutauccpur = nutauccsel/totsel
        nutauccfom = nutaucceff*nutauccpur
        
        nueccsel_of_nutauccpid  =nnutaucc[0][::-1].cumsum()[::-1]
        numuccsel_of_nutauccpid = nnutaucc[1][::-1].cumsum()[::-1]
        nutauccsel_of_nutauccpid = nnutaucc[2][::-1].cumsum()[::-1]
        ncsel_of_nutauccpid = nnutaucc[3][::-1].cumsum()[::-1]
        nueccpur_of_nutauccpid = nueccsel_of_nutauccpid/totsel
        numuccpur_of_nutauccpid = numuccsel_of_nutauccpid/totsel
        nutauccpur_of_nutauccpid = nutauccsel_of_nutauccpid/totsel
        ncpur_of_nutauccpid = ncsel_of_nutauccpid/totsel
        nuecceff_of_nutauccpid = nueccsel_of_nutauccpid/nnutaucc[0].sum()
        numucceff_of_nutauccpid = numuccsel_of_nutauccpid/nnutaucc[1].sum()
        nutaucceff_of_nutauccpid = nutauccsel_of_nutauccpid/nnutaucc[2].sum()
        nceff_of_nutauccpid = ncsel_of_nutauccpid/nnutaucc[3].sum()

    
        nutauccbin = np.argmax(nutauccfom)
        print('nutaucc FOM: ',nutauccfom[nutauccbin],' at ',nutauccbin/100)
        print('nutaucc Pur: ',nutauccpur[nutauccbin])
        print('nutaucc Eff: ',nutaucceff[nutauccbin])

        print(str(nutauccbin/100)+' & '+str(nutaucceff[nutauccbin])+' & '+str(nutauccpur[nutauccbin])+' & '+str(nutauccfom[nutauccbin]))

        print('Best FOM Bin: (NutauCCPID) ' + str(nutauccbin/100) + ', Nuecc Sel: ' + str(nueccsel_of_nutauccpid[nutauccbin]) + ', Numucc Sel: ' + str(numuccsel_of_nutauccpid[nutauccbin]) + ', Nutaucc Sel: ' + str(nutauccsel_of_nutauccpid[nutauccbin]) + ', NC Sel: ' + str(ncsel_of_nutauccpid[nutauccbin]))
        print('Best FOM Bin: (NutauCCPID) ' + str(nutauccbin/100) + ', Nuecc Eff: ' + str(nuecceff_of_nutauccpid[nutauccbin]) + ', Numucc Eff: ' + str(numucceff_of_nutauccpid[nutauccbin]) + ', Nutaucc Eff: ' + str(nutaucceff_of_nutauccpid[nutauccbin]) + ', NC Eff: ' + str(nceff_of_nutauccpid[nutauccbin]))
        print('Best FOM Bin: (NutauCCPID) ' + str(nutauccbin/100) + ', Nuecc Pur: ' + str(nueccpur_of_nutauccpid[nutauccbin]) + ', Numucc Pur: ' + str(numuccpur_of_nutauccpid[nutauccbin]) + ', Nutaucc Pur: ' + str(nutauccpur_of_nutauccpid[nutauccbin]) + ', NC Pur: ' + str(ncpur_of_nutauccpid[nutauccbin]))



        ax3[1].hist([bins[:-1],bins[:-1],bins[:-1]], bins, weights=[nutaucceff,nutauccpur,nutauccfom], histtype='step', color=['red','blue','green'], label=['Eff','Pur','FOM'])
        ax3[1].set_ylim(0,1.1)
        ax3[1].set_ylabel('FOM')
        ax3[1].set_xlabel('NutauCC PID')

        handles, labels = ax3[1].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax3[1].legend(loc='lower center', handles=handles, labels=labels)
        
        plt.savefig('plots/nutaucc_pid_'+config.name+'.png')
        plt.close()



       # nc pid
        f4, ax4 = plt.subplots(2, sharex=True)
        f4.subplots_adjust(hspace=0)

        nnc, bins, _ = ax4[0].hist([nc_of_nuecc, nc_of_numucc, nc_of_nutaucc, nc_of_nc], bins=100, range=(0,1), histtype='step', color=['blue','pink','purple','red'], label=['True NueCC', 'True NumuCC', 'True NutauCC', 'True NC'])
        ax4[0].set_ylabel('Events')

        handles, labels = ax4[0].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax4[0].legend(loc='upper center', handles=handles, labels=labels)

        # FOM
        ncsel = nnc[3][::-1].cumsum()[::-1]
        totsel = np.sum(nnc, axis=0)[::-1].cumsum()[::-1]
        nceff = ncsel/nnc[3].sum()
        ncpur = ncsel/totsel
        ncfom = nceff*ncpur
        
        nueccsel_of_ncpid  =nnc[0][::-1].cumsum()[::-1]
        numuccsel_of_ncpid = nnc[1][::-1].cumsum()[::-1]
        nutauccsel_of_ncpid = nnc[2][::-1].cumsum()[::-1]
        ncsel_of_ncpid = nnc[3][::-1].cumsum()[::-1]
        nueccpur_of_ncpid = nueccsel_of_ncpid/totsel
        numuccpur_of_ncpid = numuccsel_of_ncpid/totsel
        nutauccpur_of_ncpid = nutauccsel_of_ncpid/totsel
        ncpur_of_ncpid = ncsel_of_ncpid/totsel
        nuecceff_of_ncpid = nueccsel_of_ncpid/nnc[0].sum()
        numucceff_of_ncpid = numuccsel_of_ncpid/nnc[1].sum()
        nutaucceff_of_ncpid = nutauccsel_of_ncpid/nnc[2].sum()
        nceff_of_ncpid = ncsel_of_ncpid/nnc[3].sum()

   
        ncbin = np.argmax(ncfom)
        print('nc FOM: ',ncfom[ncbin],' at ',ncbin/100)
        print('nc Pur: ',ncpur[ncbin])
        print('nc Eff: ',nceff[ncbin])

        print(str(ncbin/100)+' & '+str(nceff[ncbin])+' & '+str(ncpur[ncbin])+' & '+str(ncfom[ncbin]))

        print('Best FOM Bin: (NCPID) ' + str(ncbin/100) + ', Nuecc Sel: ' + str(nueccsel_of_ncpid[ncbin]) + ', Numucc Sel: ' + str(numuccsel_of_ncpid[ncbin]) + ', Nutaucc Sel: ' + str(nutauccsel_of_ncpid[ncbin]) + ', NC Sel: ' + str(ncsel_of_ncpid[ncbin]))
        print('Best FOM Bin: (NCPID) ' + str(ncbin/100) + ', Nuecc Eff: ' + str(nuecceff_of_ncpid[ncbin]) + ', Numucc Eff: ' + str(numucceff_of_ncpid[ncbin]) + ', Nutaucc Eff: ' + str(nutaucceff_of_ncpid[ncbin]) + ', NC Eff: ' + str(nceff_of_ncpid[ncbin]))
        print('Best FOM Bin: (NCPID) ' + str(ncbin/100) + ', Nuecc Pur: ' + str(nueccpur_of_ncpid[ncbin]) + ', Numucc Pur: ' + str(numuccpur_of_ncpid[ncbin]) + ', Nutaucc Pur: ' + str(nutauccpur_of_ncpid[ncbin]) + ', NC Pur: ' + str(ncpur_of_ncpid[ncbin]))


        ax4[1].hist([bins[:-1],bins[:-1],bins[:-1]], bins, weights=[nceff,ncpur,ncfom], histtype='step', color=['red','blue','green'], label=['Eff','Pur','FOM'])
        ax4[1].set_ylim(0,1.1)
        ax4[1].set_ylabel('FOM')
        ax4[1].set_xlabel('NC PID')

        handles, labels = ax4[1].get_legend_handles_labels()
        handles = [plt.Line2D([], [], c=h.get_edgecolor()) for h in handles]
        ax4[1].legend(loc='lower center', handles=handles, labels=labels)
        
        plt.savefig('plots/nc_pid_'+config.name+'.png')
        plt.close()

        # confusion matrix
        def plot_cm(arr, classes):
            fig = plt.figure()
            ax = fig.add_subplot(111)

            cax = ax.matshow(arr)
            fig.colorbar(cax)

            ax.set_xticklabels([''] + classes)
            ax.set_yticklabels([''] + classes)

            plt.xlabel('Predicted')
            ax.xaxis.set_label_position('top') 
            plt.ylabel('True')

            for (i, j), z in np.ndenumerate(arr):
                ax.text(j, i, '{:0.3f}'.format(z), ha='center', va='center', color='white' if z<0.5 else 'black')

            plt.tight_layout()

        # Efficiency
        conf = conf.astype(np.float32)/np.sum(conf, axis=1)[:, np.newaxis]
        plot_cm(conf, figlabels)
        plt.savefig('plots/confusion_eff_'+config.name+'.png')
        plt.close()

        # Purity
        conf = conf.astype(np.float32)/np.sum(conf, axis=0)
        plot_cm(conf, figlabels)
        plt.savefig('plots/confusion_pur_'+config.name+'.png')
        plt.close()

        # Calculated Eff
        eff_matrix = np.array([[nuecceff_of_nueccpid[nueccbin], nuecceff_of_numuccpid[numuccbin], nuecceff_of_nutauccpid[nutauccbin], nuecceff_of_ncpid[ncbin]],
                              [numucceff_of_nueccpid[nueccbin], numucceff_of_numuccpid[numuccbin], numucceff_of_nutauccpid[nutauccbin], numucceff_of_ncpid[ncbin]],
                              [nutaucceff_of_nueccpid[nueccbin], nutaucceff_of_numuccpid[numuccbin], nutaucceff_of_nutauccpid[nutauccbin], nutaucceff_of_ncpid[ncbin]],
                              [nceff_of_nueccpid[nueccbin], nceff_of_numuccpid[numuccbin], nceff_of_nutauccpid[nutauccbin], nceff_of_ncpid[ncbin]]])
        plot_cm(eff_matrix, figlabels)
        plt.savefig('plots/calc_eff_'+config.name+'.png')
        plt.close()

        # Calculated Pur
        pur_matrix = np.array([[nueccpur_of_nueccpid[nueccbin], nueccpur_of_numuccpid[numuccbin], nueccpur_of_nutauccpid[nutauccbin], nueccpur_of_ncpid[ncbin]],
                              [numuccpur_of_nueccpid[nueccbin], numuccpur_of_numuccpid[numuccbin], numuccpur_of_nutauccpid[nutauccbin], numuccpur_of_ncpid[ncbin]],
                              [nutauccpur_of_nueccpid[nueccbin], nutauccpur_of_numuccpid[numuccbin], nutauccpur_of_nutauccpid[nutauccbin], nutauccpur_of_ncpid[ncbin]],
                              [ncpur_of_nueccpid[nueccbin], ncpur_of_numuccpid[numuccbin], ncpur_of_nutauccpid[nutauccbin], ncpur_of_ncpid[ncbin]]])
        plot_cm(pur_matrix, figlabels)
        plt.savefig('plots/calc_pur_'+config.name+'.png')
        plt.close()


    # Make a plot showing sample composition
    elif config.command == 'sample':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt

        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
        dataset = utils.dataset(config, files)
        train, test = dataset.split(frac = config.test_size)

        label = []
        # Labels to use for figure axes
        figlabels = ['NueCC', 'NumuCC', 'NutauCC', 'NC']


        for n,i in enumerate(test.ids):
            label.append(test.load_label(i))

        n , bins, _ = plt.hist(label, bins=4, range=(0,4))

        plt.gca().set_xticks([0.5,1.5, 2.5, 3.5])
        plt.gca().set_xticklabels(figlabels, ha='center')


        print(n[0])
        print(n[1])
        print(n[2])
        print(n[3])
        print(np.sum(n))

        plt.savefig('plots/test_sample.png')

        for n,i in enumerate(train.ids):
            label.append(train.load_label(i))

        n , bins, _ = plt.hist(label, bins=4, range=(0,4))

        plt.gca().set_xticks([0.5,1.5, 2.5, 3.5])
        plt.gca().set_xticklabels(figlabels, ha='center')


        plt.savefig('plots/train_sample.png')


        print(n[0])
        print(n[1])
        print(n[2])
        print(n[3])
        print(np.sum(n))

        print('NueCC weight: ', np.max(n)/n[0])
        print('NumuCC weight:  ', np.max(n)/n[1])
        print('NutauCC weight:  ', np.max(n)/n[2])
        print('NC weight:  ', np.max(n)/n[3])

    # Make a visual of the compiled model
    elif config.command == 'viewmodel':
        from keras.utils import plot_model
        import tensorflow as tf
        import keras.backend as K

        model = utils.model(config).keras_model

        model.summary()

        print('Model has ',model.count_params(),' parameters')

        def count_flops(model):
            run_meta = tf.RunMetadata()
            opts = tf.profiler.ProfileOptionBuilder.float_operation()

            # We use the Keras session graph in the call to the profiler.
            flops = tf.profiler.profile(graph=K.get_session().graph,
                                        run_meta=run_meta, cmd='op', options=opts)

            return flops.total_float_ops  # Prints the "flops" of the model.

        print(count_flops(model))

        plot_model(model, to_file='plots/model_'+config.name+'.png')

    # Generate class activation pixel maps
    elif config.command == 'classmap':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
        
        model = utils.model(config)
        model.change_activation()

        labels = ['NueCC', 'NC']

        for i in range(2):
            grad, score = model.max_image(i, return_scores=True)
            print(score)
            grad = np.reshape(grad, (2,60, 12))
            max_value = np.max(grad)

            fig = plt.figure()
            plt.suptitle(labels[i])
            for n, image in enumerate([grad[0], grad[1]]):
                a = fig.add_subplot(1, 2, n + 1)
                plt.imshow(image, vmin=0, vmax=max_value)

            fig.set_size_inches(np.array(fig.get_size_inches()) * 2)
            plt.savefig('plots/max_'+str(i)+'_'+config.name+'.png')
            plt.close()

    # Generate saliency maps for some pms
    elif config.command == 'salience':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        import cmocean
        import scipy.ndimage as ndimage

        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)][0:5]
        dataset = utils.dataset(config, files)

        model = utils.model(config)
        model.change_activation()

        names = ['NueCC', 'NC']
        norm=LogNorm()
        MIN = 0.05

        for i in range(5):
            pm = dataset.load_pm(i)
            lab = dataset.load_label(i)

            #grad = model.salience(pm, lab)
            grad = model.test(pm, lab)

            grad = np.reshape(grad, (2,60,12))
            grad[grad <= MIN] = MIN
            grad = ndimage.gaussian_filter(grad, sigma=1)
            pm   = np.reshape(pm,   (2,60,12)).astype(float)
            pm[pm==0] = np.nan

            fig = plt.figure()
            fig.add_subplot(1, 4, 1)
            plt.imshow(pm[0], interpolation = 'none', vmin=0, vmax=255, cmap='inferno')
            
            plt.text(0.1, 1.1,'True Label: '+names[lab],
                     horizontalalignment='left',
                     verticalalignment='center',
                     transform = plt.gca().transAxes,
                     fontsize=26)
            
            fig.add_subplot(1, 4, 2)
            plt.imshow(pm[0], interpolation = 'none', vmin=0, vmax=255, cmap='inferno', alpha=1.0)
            plt.imshow(grad[0], interpolation = 'none', vmin=MIN, vmax=1, cmap='cmo.deep_r', alpha=0.7, norm=norm)
            
            fig.add_subplot(1, 4, 3)
            plt.imshow(pm[1], interpolation = 'none', vmin=0, vmax=255, cmap='inferno')
            
            fig.add_subplot(1, 4, 4)
            plt.imshow(pm[1], interpolation = 'none', vmin=0, vmax=255, cmap='inferno', alpha=1.0)
            plt.imshow(grad[1], interpolation = 'none', vmin=MIN, vmax=1, cmap='cmo.deep_r', alpha=0.7, norm=norm)

            fig.set_size_inches(np.array(fig.get_size_inches()) * 4)
            plt.savefig('plots/salience_'+config.name+'_'+names[lab]+'_'+str(i)+'.png')
            plt.close()

    # Plot the loss and acc from a training log file
    elif config.command == 'loss':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import re

        i = []
        loss = []
        acc = []
        val_i = []
        val_loss = []
        val_acc = []

        for line in open('log_'+config.name+'.log'):
            m = re.search('- loss: (\d*.\d*) - acc: (\d*.\d*) - val_loss: (\d*.\d*) - val_acc: (\d*.\d*)', line)
            if m:
                loss.append(m.group(1))
                acc.append(m.group(2))
                val_loss.append(m.group(3))
                val_acc.append(m.group(4))

                i.append(len(loss))
                val_i.append(len(val_loss))
            else:
                #n = re.search('- loss: (\d*.\d*) - acc: (\d*.\d*)', line)
                n = re.search('- loss: (\d+\.\d+e?-?\d*) - acc: (\d*.\d*)', line)
                #print(line)
                if n:
                    #print(n)
                    loss.append(n.group(1))
                    acc.append(n.group(2))
                    i.append(len(loss))
        #print(loss)
        #print(acc)
        #print(val_i)
        #print(val_acc)

        i, val_i = np.array(i, dtype=int), np.array(val_i, dtype=int)
        loss, val_loss = np.array(loss, dtype=np.float32), np.array(val_loss, dtype=np.float32)
        acc, val_acc = np.array(acc, dtype=np.float32), np.array(val_acc, dtype=np.float32)

        fig, ax1 = plt.subplots()

        ax1.plot(val_i,val_loss,label='Eval Loss')
        #ax1.plot(i,loss,label='Loss')


        ax1.set_xlabel('iterations')
        ax1.set_ylabel('loss')

        h1, l1 = ax1.get_legend_handles_labels()

        ax2 = ax1.twinx()

        ax2.plot(val_i,val_acc,label='Eval Accuracy', color='xkcd:purple')
        #ax2.plot(i,acc,label='Accuracy', color='xkcd:purple')

        ax2.set_ylabel('accuracy')

        h2, l2 = ax2.get_legend_handles_labels()

        plt.legend(loc='center right', handles=h1+h2, labels=l1+l2)

        plt.savefig('plots/loss_acc_'+config.name+'.png')
        plt.close()

    elif config.command == 'viewdata':
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt

        print('Create a dataset...')
        files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
        dataset = utils.dataset(config, files)

        for i in range(10):
            pm = dataset.load_pm(i)
            lab = dataset.load_label(i)

            pm = np.reshape(pm, (2,100,80))
            
            plt.imshow(pm[0])
            plt.savefig('plots/pm_'+str(lab)+'_'+str(i)+'_X.png')
            plt.close()

            plt.imshow(pm[1])
            plt.savefig('plots/pm_'+str(lab)+'_'+str(i)+'_Y.png')
            plt.close()

    elif config.command == 'savemodel':
        from keras import backend as K
        from tensorflow.python.framework import graph_util
        import tensorflow as tf

        K.set_learning_phase(0)

        model = utils.model(config).keras_model

        num_output = 1
        pred_node_names = ['output_out']
        pred = [tf.identity(model.outputs[i], name = pred_node_names[i])
                for i in range(num_output)]

        sess = K.get_session()

        od_graph_def = graph_util.convert_variables_to_constants(sess,
                                                         sess.graph.as_graph_def(),
                                                         pred_node_names)
        frozen_graph_path = 'model_'+config.name+'.pb'
        with tf.gfile.GFile(frozen_graph_path, 'wb') as f:
            f.write(od_graph_def.SerializeToString())
    

    else:
        print('Command not supported: '+config.command)
=======
# Train the model
if config.command == 'train':
    print('Create a dataset...')
    print(config.dataset)
    files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
    # 不要过滤文件！保留所有文件以获取完整的NC数据
    # files = [f for f in files if 'nutau' not in f.lower()]  # 删除这行
    print(files)
    dataset = utils.dataset(config, files, run_info=False)
    train, test = dataset.split(frac = config.test_size)

    model = utils.model(config)
    
    model.train(train, test)

    # 根据类别数动态设置模型文件名
    if config.num_classes == 3:
        model_filename = 'weights_3_'+config.model+'_best.h5'
    else:
        model_filename = 'weights_4_'+config.model+'_best.h5'
    
    model.keras_model.save(os.path.join(config.out_directory, model_filename))

elif config.command == 'load':
    print('Create a dataset...')
    print(config.dataset)
    files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
    # 只有在三分类模式下才过滤掉nutau文件
    if config.num_classes == 3:
        files = [f for f in files if 'nutau' not in f.lower()]
    print(files)
    dataset = utils.dataset(config, files, run_info=False)

    train, test = dataset.split(frac = config.test_size)

# Make some predictions
elif config.command == 'predict':
    import time

    print('Create a dataset...')
    files = [os.path.join(config.dataset,f) for f in os.listdir(config.dataset)]
    # 不要在文件级别过滤！需要保留所有文件以获取完整的数据
    print(files)
    dataset = utils.dataset(config, files)
    train, test = dataset.split(frac = config.test_size)

    print('Loading the model...')
    model = utils.model(config)
    
    # 加载模型权重
    if config.modelfile:
        model_path = config.modelfile
    else:
        if config.num_classes == 3:
            model_path = os.path.join(config.out_directory, 'weights_3_'+config.model+'_best.h5')
        else:
            model_path = os.path.join(config.out_directory, 'weights_4_'+config.model+'_best.h5')
    
    print(f'Loading model weights from: {model_path}')
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        exit(1)
    
    # 加载模型权重
    try:
        model.keras_model.load_weights(model_path)
        print("Model weights loaded successfully!")
    except:
        print("Failed to load weights, trying to load full model...")
        model.keras_model = utils.load_model(model_path)
        print("Full model loaded successfully!")
    
    files = []
    idxs = []
    probs = []
    labels = []
    
    t0 = time.time()

    batch_size = 32
    total_samples = len(test.ids)

    print(f"Starting prediction for {total_samples} samples with batch size {batch_size}")
    
    batch_pms = []
    batch_props = []
    batch_labels = []

    for n,i in enumerate(test.ids):
        if n % 50 == 0:
            elapsed = time.time() - t0
            rate = n / max(elapsed, 0.001)
            eta = (total_samples - n) / max(rate, 0.001) if rate > 0 else 0
            print(f'{n}/{total_samples} events processed in {elapsed:.2f}s (Rate: {rate:.1f} evt/s, ETA: {eta:.1f}s)')

        # 加载数据
        prop = test.load_prop(i)
        pm = test.load_pm(i)
        label = test.load_label(i)
        
        # 根据类别数处理标签
        if label is None:
            continue
        
        batch_pms.append(pm)
        batch_props.append(prop)
        batch_labels.append(label)
        
        # 当达到批量大小或最后一批时进行预测
        if len(batch_pms) == batch_size or n == total_samples - 1:
            if len(batch_pms) > 0:  # 确保批次不为空
                batch_pms_array = np.array(batch_pms)
                batch_probs = model.keras_model.predict(batch_pms_array, verbose=0)
                
                # 保存结果
                for j, (prob, prop, label) in enumerate(zip(batch_probs, batch_props, batch_labels)):
                    files.append(prop['file'])
                    idxs.append(prop['idx'])
                    probs.append(prob)
                    labels.append(label)
            
            # 清空批量数据
            batch_pms = []
            batch_props = []
            batch_labels = []

    total_time = time.time() - t0
    print(f"Prediction completed: {len(labels)} events in {total_time:.2f}s (Rate: {len(labels)/total_time:.1f} evt/s)")

    # Print label distribution to verify we have the expected classes
    unique_labels, counts = np.unique(labels, return_counts=True)

    print("Label distribution in predictions:")
    if config.num_classes == 3:
        class_names = ['NueCC', 'NumuCC', 'NC']
    else:
        class_names = ['NueCC', 'NumuCC', 'NC', 'NutauCC']  # 修改顺序，与utils.py保持一致

    for label, count in zip(unique_labels, counts):
        class_name = class_names[label] if label < len(class_names) else f'Unknown({label})'
        print(f"  {class_name} (label {label}): {count} events")

    if not os.path.exists(config.prediction_directory):
        os.makedirs(config.prediction_directory)

    # 根据类别数动态设置预测文件名
    if config.num_classes == 3:
        prediction_file = os.path.join(config.prediction_directory, 'predictions_3_'+config.model+'.h5')
    else:
        prediction_file = os.path.join(config.prediction_directory, 'predictions_4_'+config.model+'.h5')
    
    # Save in a file for later plotting
    dt = h5py.string_dtype(encoding='utf-8', length=85)
    hf = h5py.File(prediction_file,'w')
    hf.create_dataset('files',data=np.array(files, dtype=dt), compression='gzip')
    hf.create_dataset('idxs',data=idxs, compression='gzip')
    hf.create_dataset('probs',data=probs, compression='gzip')
    hf.create_dataset('labels',data=labels, compression='gzip')
    hf.close()
    
    print(f"Saved predictions to: {prediction_file}")

# Use predictions file to make plots
elif config.command == 'plot':
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import f1_score
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

    if not os.path.exists('plots/'):
        os.makedirs('plots/')
    
    # 根据配置的类别数动态设置标签和颜色
    if config.num_classes == 3:
        prediction_file = os.path.join(config.prediction_directory, 'predictions_3_'+config.model+'.h5')
        figlabels = ['NueCC', 'NumuCC', 'NC']
        colors = ['blue', 'pink', 'red']
    elif config.num_classes == 4:
        prediction_file = os.path.join(config.prediction_directory, 'predictions_4_'+config.model+'.h5')
        figlabels = ['NueCC', 'NumuCC', 'NC', 'NutauCC']  # 修改顺序
        colors = ['blue', 'pink', 'red', 'purple']  # 调整颜色顺序
    else:
        raise ValueError(f"Unsupported num_classes: {config.num_classes}")
    
    print(f"Loading predictions from: {prediction_file}")
    
    if not os.path.exists(prediction_file):
        print(f"Error: Prediction file not found: {prediction_file}")
        print("Available files in prediction directory:")
        if os.path.exists(config.prediction_directory):
            for f in os.listdir(config.prediction_directory):
                print(f"  {f}")
        exit(1)
        
    hf = h5py.File(prediction_file, 'r')
    
    prob = hf['probs'][:]
    raw_trueid = hf['labels'][:]
    files = hf['files'][:]

    print(f"Loaded data shapes: prob={prob.shape}, trueid={raw_trueid.shape}")
    print(f"Unique true labels: {np.unique(raw_trueid)}")
    print(f"Prob shape (should be Nx{config.num_classes}): {prob.shape}")

    # 确保数据与配置的类别数匹配
    if prob.shape[1] != config.num_classes:
        print(f"Error: Expected {config.num_classes} classes, got {prob.shape[1]}")
        exit(1)
    
    # 根据类别数过滤有效标签
    valid_labels = list(range(config.num_classes))
    valid_mask = np.isin(raw_trueid, valid_labels)
    prob = prob[valid_mask]
    raw_trueid = raw_trueid[valid_mask]
    files = files[valid_mask]
    
    print(f"After filtering: prob={prob.shape}, trueid={raw_trueid.shape}")
    print(f"Unique true labels after filtering: {np.unique(raw_trueid)}")

    # 数据复制逻辑（可以根据需要调整复制倍数）
    probs = []
    trueid = []

    # for i in range(len(files)): 
    #     if 'numu' in files[i].decode('utf-8'):
    #         # Replicate numu events 131 times
    #         for _ in range(131):
    #             probs.append(prob[i])
    #             trueid.append(raw_trueid[i])
    #     elif 'nue' in files[i].decode('utf-8'):
    #         # Replicate nue events 24 times  
    #         for _ in range(24):
    #             probs.append(prob[i])
    #             trueid.append(raw_trueid[i])
    #     else:
    #         # NC/NutauCC events - no replication
    #         probs.append(prob[i])
    #         trueid.append(raw_trueid[i])

    # probs = np.array(probs)
    # trueid = np.array(trueid)

    probs = prob
    trueid = raw_trueid
    
    hf.close()

    print(f"Final data shapes: probs={probs.shape}, trueid={trueid.shape}")
    print(f"Final unique true labels: {np.unique(trueid)}")

    # 确保数据与配置的类别数匹配
    assert probs.shape[1] == config.num_classes, f"Expected {config.num_classes} classes, got {probs.shape[1]}"
    expected_labels = set(range(config.num_classes))
    actual_labels = set(np.unique(trueid))
    assert actual_labels <= expected_labels, f"Unexpected labels: {actual_labels}, expected subset of: {expected_labels}"

    # 根据类别数动态提取类别概率
    class_probs = {}
    class_prob_by_true = {}
    
    for class_idx in range(config.num_classes):
        class_name = figlabels[class_idx].lower()
        class_probs[class_name] = probs[:, class_idx]
        class_prob_by_true[class_name] = {}
        
        for true_class_idx in range(config.num_classes):
            class_prob_by_true[class_name][true_class_idx] = probs[trueid == true_class_idx, class_idx]

    pred = np.argmax(probs, axis=1)

    # 创建混淆矩阵，使用配置的类别数
    conf = confusion_matrix(trueid, pred, labels=list(range(config.num_classes)))
    print(f"Confusion matrix shape: {conf.shape}")
    print("Confusion matrix:")
    print(conf)

    f1 = f1_score(trueid, pred, labels=list(range(config.num_classes)), average='weighted')
    print('F1 Harmonic: '+str(f1))

    # Helper function to get color from matplotlib objects
    def get_color(h):
        if isinstance(h, mpl.patches.Polygon):
            facecolor = h.get_facecolor()
            return facecolor[:3] if isinstance(facecolor, (tuple, list, np.ndarray)) else facecolor
        return h.get_color()

    # Sample distribution plot
    plt.figure(figsize=(8, 6))
    plt.hist([trueid, pred], bins=config.num_classes, range=(0, config.num_classes), 
             histtype='step', color=['blue', 'red'], label=['True', 'Predicted'])
    plt.xlabel('Label')
    plt.ylabel('Events')

    handles, labels = plt.gca().get_legend_handles_labels()
    handles = [plt.Line2D([], [], color=get_color(h)) for h in handles]
    plt.legend(loc='upper right', handles=handles, labels=labels)

    # 动态设置x轴刻度
    tick_positions = [i + 0.5 for i in range(config.num_classes)]
    plt.gca().set_xticks(tick_positions)
    plt.gca().set_xticklabels(figlabels, ha='center')

    plt.tight_layout()
    plt.savefig('plots/a_sample_pred_'+config.name+'.png')
    plt.close()

    # 动态打印各类别统计
    print_str_parts = []
    for i in range(config.num_classes):
        count = np.count_nonzero(trueid == i)
        print_str_parts.append(f'{figlabels[i]}: {count}')
    print('TrueID: ' + ', '.join(print_str_parts))
    
    pred_str_parts = []
    for i in range(config.num_classes):
        count = np.count_nonzero(pred == i)
        pred_str_parts.append(f'{figlabels[i]}: {count}')
    print('Pred: ' + ', '.join(pred_str_parts))

    # Enhanced class analysis function (动态适配类别数)
    def enhanced_class_analysis(class_scores, trueid, class_idx, class_name, colors):
        """Enhanced analysis with 2x2 subplot layout for dynamic class number"""
        
        # Build histogram data for each true class (动态类别数)
        nbins = 100
        bins = np.linspace(0, 1, nbins+1)
        class_hist_data = []
        for true_class in range(config.num_classes):  # 使用配置的类别数
            hist, _ = np.histogram(class_scores[trueid == true_class], bins=bins)
            class_hist_data.append(hist)
        class_hist_data = np.array(class_hist_data)
        
        # Create 2x2 subplot
        f, ax = plt.subplots(2, 2, figsize=(12, 10))
        f.subplots_adjust(hspace=0.3, wspace=0.3)
        
        # Top left: Score distribution
        for i in range(config.num_classes):  # 使用配置的类别数
            ax[0, 0].step(bins[:-1], class_hist_data[i], where='post', 
                         color=colors[i], label=f'True {figlabels[i]}')
        
        ax[0, 0].set_ylabel('Events')
        ax[0, 0].set_xlabel(f'{class_name} Score')
        ax[0, 0].set_title('Score Distribution')
        ax[0, 0].legend(loc='upper right', fontsize=8)
        ax[0, 0].grid(True, alpha=0.3)
        
        # Determine if log scale is needed
        max_vals = [np.max(hist) for hist in class_hist_data if np.sum(hist) > 0]
        min_vals = [np.min(hist[hist > 0]) for hist in class_hist_data if np.sum(hist > 0) > 0]
        
        if max_vals and min_vals:
            max_val = np.max(max_vals)
            min_val = np.min(min_vals)
            if max_val / max(min_val, 0.1) > 100:
                ax[0, 0].set_yscale('log')
        
        # Calculate FOM metrics
        target_sel = class_hist_data[class_idx][::-1].cumsum()[::-1]
        total_sel = np.sum(class_hist_data, axis=0)[::-1].cumsum()[::-1]
        
        class_total = max(class_hist_data[class_idx].sum(), 1)
        eff = target_sel / class_total
        
        pur = np.zeros_like(total_sel, dtype=float)
        nonzero_mask = total_sel > 0
        pur[nonzero_mask] = target_sel[nonzero_mask] / total_sel[nonzero_mask]
        
        fom = eff * pur
        
        # Find best threshold
        min_bin, max_bin = 5, 95
        valid_range = slice(min_bin, max_bin)
        
        if np.sum(fom[valid_range]) > 0 and np.max(fom[valid_range]) > 0:
            best_bin = min_bin + np.argmax(fom[valid_range])
        else:
            best_bin = 50
        
        best_thr = bins[best_bin]
        
        # Top right: Efficiency/Purity/FOM curves
        ax[0, 1].step(bins[:-1], eff, where='post', color='red', label='Efficiency')
        ax[0, 1].step(bins[:-1], pur, where='post', color='blue', label='Purity')
        ax[0, 1].step(bins[:-1], fom, where='post', color='green', label='FOM')
        
        y_max = min(1.1, max(0.2, np.max([np.max(eff), np.max(pur), np.max(fom)]) * 1.1))
        ax[0, 1].set_ylim(0, y_max)
        ax[0, 1].set_ylabel('Value')
        ax[0, 1].set_xlabel(f'{class_name} Score')
        ax[0, 1].set_title('Efficiency, Purity & FOM')
        ax[0, 1].legend(loc='lower center', fontsize=8)
        ax[0, 1].grid(True, alpha=0.3)
        
        # Add best threshold line
        ax[0, 1].axvline(x=best_thr, color='gray', linestyle='--', alpha=0.7)
        ax[0, 1].text(best_thr, 0.95*ax[0, 1].get_ylim()[1], f'Th: {best_thr:.2f}',
                      ha='center', va='top', bbox=dict(facecolor='white', alpha=0.7),
                      fontsize=8)
        
        # Bottom left: ROC curve
        y_true_binary = (trueid == class_idx).astype(int)
        y_scores = class_scores
        
        try:
            fpr, tpr, roc_thresholds = roc_curve(y_true_binary, y_scores)
            roc_auc = auc(fpr, tpr)
            
            ax[1, 0].plot(fpr, tpr, color='darkorange', lw=2,
                         label=f'{class_name} (AUC = {roc_auc:.3f})')
            ax[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                         label='Random (AUC = 0.500)')
            
            ax[1, 0].set_xlim([0.0, 1.0])
            ax[1, 0].set_ylim([0.0, 1.05])
            ax[1, 0].set_xlabel('False Positive Rate')
            ax[1, 0].set_ylabel('True Positive Rate')
            ax[1, 0].set_title(f'ROC Curve - {class_name}')
            ax[1, 0].legend(loc="lower right", fontsize=8)
            ax[1, 0].grid(True, alpha=0.3)
            
            print(f'  {class_name} AUC: {roc_auc:.4f}')
            
        except Exception as e:
            print(f"  {class_name} ROC calculation error: {e}")
            ax[1, 0].text(0.5, 0.5, f'ROC calculation failed\n{str(e)}', 
                         ha='center', va='center', transform=ax[1, 0].transAxes)
            ax[1, 0].set_title(f'ROC Curve - {class_name} (Error)')
            roc_auc = 0.0
        
        # Bottom right: Precision-Recall curve
        try:
            precision, recall, pr_thresholds = precision_recall_curve(y_true_binary, y_scores)
            avg_precision = average_precision_score(y_true_binary, y_scores)
            
            ax[1, 1].plot(recall, precision, color='darkorange', lw=2,
                         label=f'{class_name} (AP = {avg_precision:.3f})')
            
            baseline = np.sum(y_true_binary) / len(y_true_binary)
            ax[1, 1].axhline(y=baseline, color='navy', linestyle='--', lw=2,
                           label=f'Baseline (AP = {baseline:.3f})')
            
            ax[1, 1].set_xlim([0.0, 1.0])
            ax[1, 1].set_ylim([0.0, 1.05])
            ax[1, 1].set_xlabel('Recall')
            ax[1, 1].set_ylabel('Precision')
            ax[1, 1].set_title(f'Precision-Recall Curve - {class_name}')
            ax[1, 1].legend(loc="lower left", fontsize=8)
            ax[1, 1].grid(True, alpha=0.3)
            
            print(f'  {class_name} Average Precision: {avg_precision:.4f}')
            
        except Exception as e:
            print(f"  {class_name} PR curve calculation error: {e}")
            ax[1, 1].text(0.5, 0.5, f'PR curve calculation failed\n{str(e)}', 
                         ha='center', va='center', transform=ax[1, 1].transAxes)
            ax[1, 1].set_title(f'PR Curve - {class_name} (Error)')
            avg_precision = 0.0
        
        # Set overall title
        f.suptitle(f'{class_name} Classification Analysis', fontsize=14, y=0.95)
        
        # Print metrics
        print(f'{class_name} FOM: {fom[best_bin]:.4f} at {best_bin/100:.2f}')
        print(f'{class_name} Pur: {pur[best_bin]:.4f}')
        print(f'{class_name} Eff: {eff[best_bin]:.4f}')
        
        # Calculate detailed metrics for all classes
        class_sel = {}
        class_eff = {}
        class_pur = {}
        
        for i in range(config.num_classes):  # 使用配置的类别数
            sel_i = class_hist_data[i][::-1].cumsum()[::-1]
            class_sel[figlabels[i]] = sel_i[best_bin]
            class_eff[figlabels[i]] = sel_i[best_bin] / max(class_hist_data[i].sum(), 1)
            if total_sel[best_bin] > 0:
                class_pur[figlabels[i]] = sel_i[best_bin] / total_sel[best_bin]
            else:
                class_pur[figlabels[i]] = 0.0
        
        print(f'Best FOM Bin: ({class_name}PID) {best_bin/100:.2f}')
        for cls in figlabels:
            print(f'  {cls} - Sel: {class_sel[cls]}, Eff: {class_eff[cls]:.4f}, Pur: {class_pur[cls]:.4f}')
        
        plt.tight_layout()
        plt.savefig(f'plots/{class_name.lower()}_analysis_{config.name}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'threshold': best_thr,
            'eff': eff[best_bin],
            'pur': pur[best_bin],
            'fom': fom[best_bin],
            'auc': roc_auc if 'roc_auc' in locals() else 0.0,
            'avg_precision': avg_precision if 'avg_precision' in locals() else 0.0,
            'class_eff': class_eff,
            'class_pur': class_pur,
            'class_sel': class_sel
        }

    # Run enhanced analysis for each class (动态类别数)
    print("\nRunning enhanced class analysis...")
    
    metrics = {}
    
    # 动态为每个类别运行分析
    for class_idx in range(config.num_classes):
        class_name = figlabels[class_idx]
        class_scores = class_probs[class_name.lower()]
        
        print(f"\n{class_name} Analysis:")
        metrics[class_name] = enhanced_class_analysis(class_scores, trueid, class_idx, class_name, colors)

    # Enhanced confusion matrix plotting (动态适配类别数)
    def plot_enhanced_cm(arr, classes, output_path, title):
        """Enhanced confusion matrix with better formatting"""
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        
        is_count_data = np.all(arr >= 1) and np.any(arr > 10)
        
        if is_count_data:
            cax = ax.matshow(arr, cmap='Blues')
            vmin, vmax = 0, np.max(arr)
        else:
            cax = ax.matshow(arr, cmap='Blues', vmin=0.0, vmax=1.0)
        
        fig.colorbar(cax)
        
        plt.title(title, y=1.08, fontsize=14)
        
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        
        plt.xlabel('Predicted')
        ax.xaxis.set_label_position('top') 
        plt.ylabel('True')
        
        # Add grid
        ax.set_xticks(np.arange(-.5, len(classes), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(classes), 1), minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.2)
        
        # Add text annotations
        for (i, j), z in np.ndenumerate(arr):
            if abs(z) < 1e-6:
                continue
            
            if is_count_data:
                text = f'{int(z)}'
                threshold = np.max(arr) * 0.5
            else:
                text = f'{z:.3f}'
                threshold = 0.3
            
            text_color = 'white' if z > threshold else 'black'
            weight = 'bold' if z > threshold else 'normal'
            ax.text(j, i, text, ha='center', va='center', 
                    color=text_color, fontweight=weight, fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    # Generate all confusion matrices
    print("\nGenerating confusion matrices...")
    
    # Original counts
    plot_enhanced_cm(conf.astype(float), figlabels, 
                    'plots/confusion_counts_'+config.name+'.png',
                    'Confusion Matrix (Event Counts)')

    # Efficiency (row normalized)
    eff_conf = conf.astype(np.float32)/np.sum(conf, axis=1)[:, np.newaxis]
    plot_enhanced_cm(eff_conf, figlabels, 
                    'plots/confusion_eff_'+config.name+'.png',
                    'Efficiency (Row Normalized)')

    # Purity (column normalized)
    pur_conf = conf.astype(np.float32)/np.sum(conf, axis=0)
    plot_enhanced_cm(pur_conf, figlabels, 
                    'plots/confusion_pur_'+config.name+'.png',
                    'Purity (Column Normalized)')

    # Save metrics summary
    summary_path = 'plots/metrics_summary_'+config.name+'.txt'
    with open(summary_path, 'w') as f:
        class_str = f"{config.num_classes}-Class: " + ", ".join(figlabels)
        f.write(f"Classification Metrics Summary ({class_str})\n")
        f.write("="*60 + "\n\n")
        f.write(f"Overall F1 Score: {f1:.4f}\n\n")
        
        for class_name, metric in metrics.items():
            f.write(f"{class_name}:\n")
            f.write(f"  Threshold: {metric['threshold']:.4f}\n")
            f.write(f"  Efficiency: {metric['eff']:.4f}\n")
            f.write(f"  Purity: {metric['pur']:.4f}\n")
            f.write(f"  FOM: {metric['fom']:.4f}\n")
            f.write(f"  AUC: {metric['auc']:.4f}\n")
            f.write(f"  Average Precision: {metric['avg_precision']:.4f}\n")
            
            f.write("  Class-wise Selections:\n")
            for cls, sel in metric['class_sel'].items():
                f.write(f"    {cls}: {sel}\n")
            
            f.write("  Class-wise Efficiencies:\n")
            for cls, eff in metric['class_eff'].items():
                f.write(f"    {cls}: {eff:.4f}\n")
            
            f.write("  Class-wise Purities:\n")
            for cls, pur in metric['class_pur'].items():
                f.write(f"    {cls}: {pur:.4f}\n")
            
            f.write("\n")
    
    print(f"Saved detailed metrics summary to {summary_path}")
    print(f"Enhanced plotting completed successfully for {config.num_classes}-class system!")
>>>>>>> 607f0df (Initial commit with energy reconstruction analysis)
