# -*- coding: utf-8 -*-
import sys
import os
import math
from collections import defaultdict
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境

def parse_gff(gff_file):
    """解析GFF文件，提取重复序列信息和染色体长度"""
    chrom_data = defaultdict(list)
    chrom_lengths = {}
    
    with open(gff_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '###' or not line.strip():
                continue
                
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
                
            chrom = parts[0]
            start = int(parts[3])
            end = int(parts[4])
            attrs = parts[8]
            
            # 从attributes中提取classification，不区分classification的大小写
            classification = None
            for attr in attrs.split(';'):
                if attr.lower().startswith('classification='):
                    classification = attr.split('=')[1]
                    break
            if not classification:
                continue
           
            # 提取一级分类
            te_type = classification.split('/')[0]
            
            # 只保留需要的类型：LTR, LINE, SINE, DNA, unknown
            if te_type in ['LTR', 'LINE', 'SINE', 'DNA', 'unknown']:
                chrom_data[chrom].append((start, end, te_type))
                # 更新染色体长度
                if chrom not in chrom_lengths or end > chrom_lengths[chrom]:
                    chrom_lengths[chrom] = end
    
    return chrom_data, chrom_lengths

def merge_intervals(intervals):
    """合并重叠的区间并计算总长度"""
    if not intervals:
        return 0
        
    # 按起始位置排序
    intervals.sort(key=lambda x: x[0])
    
    merged = []
    current_start, current_end = intervals[0]
    
    for start, end in intervals[1:]:
        if start <= current_end + 1:  # 允许相邻区间合并
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    
    merged.append((current_start, current_end))
    
    # 计算总长度
    total_length = 0
    for s, e in merged:
        total_length += e - s + 1
    
    return total_length

def calculate_overlap(start1, end1, start2, end2):
    """计算两个区间的重叠长度"""
    overlap_start = max(start1, start2)
    overlap_end = min(end1, end2)
    return max(0, overlap_end - overlap_start + 1) if overlap_start <= overlap_end else 0

def generate_windows(chrom_len):
    """生成100个3Mb窗口，自适应步长"""
    WINDOW_SIZE = 3000000  # 3Mb窗口
    
    if chrom_len <= WINDOW_SIZE:
        # 对于小于3Mb的染色体，只生成一个窗口
        return [(1, chrom_len)]
    
    # 计算自适应步长
    step = (chrom_len - WINDOW_SIZE) / 99.0
    windows = []
    for i in range(100):
        start_pos = 1 + round(i * step)
        end_pos = start_pos + WINDOW_SIZE - 1
        if end_pos > chrom_len:
            end_pos = chrom_len
        windows.append((int(start_pos), int(end_pos)))
    return windows

def process_single_gff(sample_id, base_dir, gff_path=None, output_path=None):
    """处理单个GFF文件并生成txt输出"""
    
    # 构建输入和输出路径
    input_dir = os.path.join(base_dir, str(sample_id))
    gff_file = gff_path or os.path.join(input_dir, f"{sample_id}out.gff3")
    output_file = output_path or os.path.join(input_dir, f"{sample_id}output.txt")
    
    # 检查输入文件是否存在
    if not os.path.exists(gff_file):
        print(f"警告：找不到文件 {gff_file}，跳过样本 {sample_id}")
        return False
    
    try:
        chrom_data, chrom_lengths = parse_gff(gff_file)
        
        # 如果没有数据，跳过
        if not chrom_data:
            print(f"警告：样本 {sample_id} 没有找到有效的TE数据")
            return False
            
    except Exception as e:
        print(f"错误：处理样本 {sample_id} 时出错: {e}")
        return False
    
    # 生成输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        # 输出表头
        f.write("Chr\tFrom\tTo\tLTR\tLINE\tSINE\tDNA\tunknown\tTE\n")
        
        # 1. 全基因组统计
        genome_total = 0
        type_genome = defaultdict(int)
        te_genome_intervals = []  # 用于去重计算总TE
        
        # 计算全基因组总长度
        for chrom, length in chrom_lengths.items():
            genome_total += length
        
        # 收集全基因组重复序列
        for chrom, repeats in chrom_data.items():
            for start, end, te_type in repeats:
                type_genome[te_type] += (end - start + 1)
                te_genome_intervals.append((start, end))

        # 合并全基因组重复区间（去重）
        te_genome_merged_length = merge_intervals(te_genome_intervals)
        
        # 计算全基因组比例
        ltr_ratio = type_genome['LTR'] / genome_total if genome_total > 0 else 0
        line_ratio = type_genome['LINE'] / genome_total if genome_total > 0 else 0
        sine_ratio = type_genome['SINE'] / genome_total if genome_total > 0 else 0
        dna_ratio = type_genome['DNA'] / genome_total if genome_total > 0 else 0
        unk_ratio = type_genome['unknown'] / genome_total if genome_total > 0 else 0
        te_ratio = ltr_ratio + line_ratio + sine_ratio + dna_ratio + unk_ratio
        
        # 输出全基因组结果
        f.write(f"whole_genome\t1\t{genome_total}\t"
              f"{ltr_ratio:.4f}\t{line_ratio:.4f}\t{sine_ratio:.4f}\t"
              f"{dna_ratio:.4f}\t{unk_ratio:.4f}\t{te_ratio:.4f}\n")
        
        # 2. 处理每个染色体的滑动窗口
        for chrom, repeats in chrom_data.items():
            chrom_len = chrom_lengths.get(chrom, 0)
            if chrom_len == 0:
                continue  # 跳过长度为0的染色体
                
            windows = generate_windows(chrom_len)
            
            # 处理每个窗口
            for start_win, end_win in windows:
                window_len = end_win - start_win + 1
                
                # 收集当前窗口的重复序列
                type_intervals = defaultdict(list)
                te_window_intervals = []  # 用于去重计算总TE
                
                for r_start, r_end, r_type in repeats:
                    overlap = calculate_overlap(start_win, end_win, r_start, r_end)
                    if overlap > 0:
                        # 计算实际重叠部分
                        overlap_start = max(r_start, start_win)
                        overlap_end = min(r_end, end_win)
                        
                        # 添加到类型特定列表
                        type_intervals[r_type].append((overlap_start, overlap_end))
                        # 添加到总TE列表（用于去重）
                        te_window_intervals.append((overlap_start, overlap_end))
                
                # 计算每个类型的比例（合并重叠区间）
                type_lengths = {}
                for te_type in ['LTR', 'LINE', 'SINE', 'DNA', 'unknown']:
                    if te_type in type_intervals:
                        type_lengths[te_type] = merge_intervals(type_intervals[te_type])
                    else:
                        type_lengths[te_type] = 0
                
                # 计算总TE比例（去重）
                te_merged_length = merge_intervals(te_window_intervals)
                
                # 计算比例
                ltr_ratio = type_lengths['LTR'] / window_len if window_len > 0 else 0.0
                line_ratio = type_lengths['LINE'] / window_len if window_len > 0 else 0.0
                sine_ratio = type_lengths['SINE'] / window_len if window_len > 0 else 0.0
                dna_ratio = type_lengths['DNA'] / window_len if window_len > 0 else 0.0
                unk_ratio = type_lengths['unknown'] / window_len if window_len > 0 else 0.0
                te_ratio = te_merged_length / window_len if window_len > 0 else 0.0
                
                # 输出结果（保留4位小数）
                f.write(f"{chrom}\t{start_win}\t{end_win}\t"
                      f"{ltr_ratio:.4f}\t{line_ratio:.4f}\t{sine_ratio:.4f}\t"
                      f"{dna_ratio:.4f}\t{unk_ratio:.4f}\t{te_ratio:.4f}\n")
    
    print(f"样本 {sample_id}: 成功生成 {output_file}")
    return True

def generate_scatter_plot(sample_id, base_dir, txt_path=None, plot_path=None):
    """为单个样本生成散点图"""
    
    input_dir = os.path.join(base_dir, str(sample_id))
    txt_file = txt_path or os.path.join(input_dir, f"{sample_id}output.txt")
    plot_file = plot_path or os.path.join(input_dir, f"{sample_id}_te_scatter.png")
    
    # 检查输入文件是否存在
    if not os.path.exists(txt_file):
        print(f"警告：找不到文件 {txt_file}，跳过样本 {sample_id} 的散点图生成")
        return False
    
    try:
        # 读取数据
        df = pd.read_csv(txt_file, sep='\t', encoding='utf-8')
        
        # 剔除掉 'whole_genome' 这一行
        df = df[df['Chr'] != 'whole_genome']
        
        # 如果没有数据，跳过
        if len(df) == 0:
            print(f"警告：样本 {sample_id} 没有有效数据用于绘图")
            return False
        
        # 初始化新的列，分别用于记录连续的位置和对应的染色体
        df['Continuous_Position'] = 0
        df['Scaffold_Identifier'] = pd.Categorical(df['Chr']).codes
        
        # 定义一个较大的间隔（根据需求来调整）
        scaffold_gap = 300  # 将间隔增大，使不同scaffold更分离
        
        # 计算连续位置：对于每个 scaffold，将其位置累加
        current_position = 0
        scaffold_boundaries = {}  # 记录每个scaffold的起始位置用于添加标签
        
        for scaffold_id in df['Scaffold_Identifier'].unique():
            scaffold_data = df[df['Scaffold_Identifier'] == scaffold_id]
            scaffold_name = scaffold_data['Chr'].iloc[0]
            
            # 记录当前scaffold的起始位置
            scaffold_boundaries[scaffold_name] = current_position
            
            # 为当前 scaffold 的每个位置加上累计的偏移量
            df.loc[df['Scaffold_Identifier'] == scaffold_id, 'Continuous_Position'] = (
                scaffold_data['From'] + current_position
            )
            
            # 每个 scaffold 之间加入固定的间隔
            current_position += scaffold_gap + scaffold_data['To'].max()
        
        # 创建图形
        plt.figure(figsize=(16, 8))
        
        # 使用高对比度的颜色映射
        num_scaffolds = len(df['Scaffold_Identifier'].unique())
        cmap = colormaps.get_cmap('tab20').resampled(num_scaffolds)
        
        # 绘制散点图，增大点尺寸，添加明显的黑色边缘
        scatter = plt.scatter(
            df['Continuous_Position'], 
            df['TE'],
            c=df['Scaffold_Identifier'],
            cmap=cmap,
            edgecolors='black',  # 黑色边缘增强对比度
            s=70,               # 增大点的大小
            alpha=0.7           # 稍微降低透明度增强颜色区分
        )
        
        # 添加每个scaffold的标签
        for scaffold_name, position in scaffold_boundaries.items():
            plt.axvline(x=position, color='gray', linestyle='--', alpha=0.5)
            plt.text(
                x=position + scaffold_gap/4, 
                y=plt.ylim()[1]*0.95, 
                s=scaffold_name,
                rotation=45,
                fontsize=8,  # 稍微调小字体
                ha='left',
                va='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
            )
        
        # 设置图表标题和标签
        plt.title(f"Sample {sample_id}: Total TE Distribution Across Genomic Scaffolds", fontsize=16)
        plt.xlabel("Continuous Genomic Position", fontsize=12)
        plt.ylabel("Total TE Proportion", fontsize=12)
        
        # 添加颜色条并设置标签
        cbar = plt.colorbar(scatter, pad=0.02)
        cbar.set_label('Scaffold ID', fontsize=12)
        
        # 优化网格
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形释放内存
        
        print(f"样本 {sample_id}: 成功生成 {plot_file}")
        return True
        
    except Exception as e:
        print(f"错误：为样本 {sample_id} 生成散点图时出错: {e}")
        plt.close()  # 确保图形被关闭
        return False
