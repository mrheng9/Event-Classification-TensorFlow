import utils
import configargparse
import os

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
    
    parser.add_argument('--map_location')
    parser.add_argument('--lab_location')
    
    parser.add_argument('--num_classes', type=int)
    config = parser.parse_args()

    parser.print_values()

   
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
