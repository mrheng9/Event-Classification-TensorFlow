import utils as utils
import configargparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
    parser.add_argument('--prediction_directory')
    
    parser.add_argument('--map_location')
    parser.add_argument('--lab_location')
    
    parser.add_argument('--num_classes', type=int)
    parser.add_argument('--use_class_weights', action='store_true')
    config = parser.parse_args()

    parser.print_values()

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