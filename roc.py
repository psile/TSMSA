import glob
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
# 确保结果文件夹存在
results_dir = "results" #C:\\Users\\Administrator\\Desktop\\sirstaug\\
os.makedirs(results_dir, exist_ok=True)
method_order = [
    'TopHat',
    'PSTNN',
    'WSLCM',
    'RLCM',
    'ADMD',
    'ACM',
    'ALC',
    'ISTDU',
    'DNA',
    'SEFFN'
]

# 配置图表的样式参数
myparams = {
    'xtick.direction': 'in',
    'xtick.major.size': '3',
    'xtick.major.width': '0.5',
    'xtick.minor.size': '1.5',
    'xtick.minor.width': '0.5',
    'xtick.minor.visible': 'True',
    'xtick.top': 'True',
    'ytick.direction': 'in',
    'ytick.major.size': '3',
    'ytick.major.width': '0.5',
    'ytick.minor.size': '1.5',
    'ytick.minor.width': '0.5',
    'ytick.minor.visible': 'True',
    'ytick.right': 'True',
    'axes.linewidth': '0.5',
    'grid.linewidth': '0.5',
    'lines.linewidth': '1.',
    'lines.markersize': '3',
    'legend.frameon': 'True',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': '0.05',
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'dejavusans',
    'axes.labelsize': '8',
    'xtick.labelsize': '8',
    'ytick.labelsize': '8',
    'legend.fontsize': '8',
    'font.size': '8'
}
plt.rcParams.update(myparams)


# 读取数据的函数
def read_data_from_txt(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
        tp = [float(x) for x in lines[0].strip().split(",")]
        fp = [float(x) for x in lines[1].strip().split(",")]
    return tp, fp

# 获取所有方法的TXT文件路径
method_files = glob.glob("txt/*.txt")#C:\\Users\\Administrator\\Desktop\\sirstaug\\*.txt

# 对文件进行排序，以确保绘制顺序与method_order一致
#method_files_sorted = sorted(method_files, key=lambda x: method_order.index(os.path.splitext(os.path.basename(x))[0]))

# 绘制ROC曲线的函数
def plot_roc_curve(method_files):
    plt.figure(figsize=(5, 4))


        # 根据方法名选择颜色，如果方法名不在字典中，使用默认颜色

    for file_path in method_files:#method_files_sorted:
        tp, fp = read_data_from_txt(file_path)
        method_name = os.path.splitext(os.path.basename(file_path))[0]  # 去除扩展名获取方法名称
        # color = method_colors.get(method_name, 'gray')  # 从之前定义的字典中获取颜色
        if method_name == 'SEFFN':
            plt.plot(fp, tp,label=method_name, color='deepskyblue')
            plt.legend(facecolor='yellow', edgecolor='black', framealpha=1)
        else:
            plt.plot(fp, tp, label=method_name)
            plt.legend(facecolor='yellow', edgecolor='black', framealpha=1)


    plt.grid(linestyle='-.')
    plt.legend(facecolor='white', framealpha=1)


    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curve on Sirst Aug dataset')
    plt.xlim(0,0.0005)  # x轴从0开始，最大值略大于最大FP值

    plt.ylim(0, 1.0)  # y轴从0到1
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8,1], ['0', '0.2', '0.4', '0.6', '0.8','1'])
    plt.xticks([0, 0.0001,0.0002,0.0003, 0.0004,0.0005], ['0', '1','2', '3', '4', '5'])
    # plt.gca().xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    # plt.text(6,4, 'Scale: ×10⁻⁴', horizontalalignment='right')
    plt.figtext(0.9, 0.07, '×10⁻⁴', ha='right', va='top')
    # plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "all_methods_roc.png"), dpi=500) \
    # plt.figtext(0.95, -0.05, '×10⁻⁴', ha='right', va='top')
    plt.show()


# 获取所有方法的TXT文件路径
# method_files = glob.glob("C:\\Users\\Administrator\\Desktop\\method\\sirstaug\\*.txt")

# 绘制所有方法的ROC曲线
plot_roc_curve(method_files)
