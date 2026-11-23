"""仅核对报告存档指标，不运行仿真、不重新训练，也不覆盖结果文件。"""
import argparse
import json
from pathlib import Path
from console_cn import TITLES, print_result, print_unified_table


def main():
    parser = argparse.ArgumentParser(description='以中文显示报告存档结果；不重新计算实验。')
    parser.add_argument('--chapter', choices=list(TITLES), help='只显示指定模块；省略则显示全部。')
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / 'results_summary_0795.json'
    summary = json.loads(path.read_text(encoding='utf-8'))
    print('【报告存档数据核对】学号后四位：0795；随机种子：795')
    print('以下读取随工程提供的报告存档，不代表本次重新计算；耗时为原运行记录。')
    for chapter in ([args.chapter] if args.chapter else TITLES):
        print_result(chapter, summary[chapter], source='报告存档数据')
    if args.chapter in (None, 'unified_benchmark'):
        print_unified_table(summary)


if __name__ == '__main__':
    main()
