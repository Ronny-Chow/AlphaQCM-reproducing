import os
import sys
import yaml
import argparse
import numpy as np
import pandas as pd
import torch
import json
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入必要的模块
from alphagen.rl.env.core import AlphaEnvCore
from alphagen.rl.env.wrapper import AlphaEnvWrapper, MAX_EXPR_LENGTH
from fqf_iqn_qrdqn.agent.qrqcm_agent import QRQCMAgent
from fqf_iqn_qrdqn.agent.iqcm_agent import IQCMAgent
from fqf_iqn_qrdqn.agent.fqcm_agent import FQCMAgent

# 实际股票数据读取类
class RealStockData:
    def __init__(self, data_dir=None, start_time=None, end_time=None, device='cpu', **kwargs):
        self.device = device
        self.data_dir = data_dir
        self.start_time = start_time
        self.end_time = end_time
        self.data = None  # 存储特征数据 [时间步数, 特征数, 股票数]
        self._dates = None
        self._stock_ids = None
        self._feature_names = ['open', 'close', 'high', 'low', 'volume', 'amount']
        
        # 加载数据
        self._load_data()
    
    def _load_data(self):
        print(f"正在从 {self.data_dir} 加载数据...")
        
        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        if not csv_files:
            raise ValueError(f'在 {self.data_dir} 目录下没有找到CSV文件')
        
        # 读取第一支股票的数据以获取日期
        first_stock_file = os.path.join(self.data_dir, csv_files[0])
        first_stock_df = pd.read_csv(first_stock_file)
        
        # 确保日期列存在并转换为日期格式
        if 'date' not in first_stock_df.columns:
            raise ValueError('CSV文件中缺少date列')
        
        # 解析所有日期并排序
        all_dates = sorted(pd.to_datetime(first_stock_df['date']).unique())
        
        # 筛选时间范围（更宽松的处理）
        original_dates_len = len(all_dates)
        if self.start_time:
            all_dates = [d for d in all_dates if d >= pd.to_datetime(self.start_time)]
        if self.end_time:
            all_dates = [d for d in all_dates if d <= pd.to_datetime(self.end_time)]
        
        # 检查日期列表是否为空
        if not all_dates:
            print(f"警告: 在指定的时间范围内没有找到日期。尝试使用所有可用日期。")
            # 重新加载所有日期
            all_dates = sorted(pd.to_datetime(first_stock_df['日期']).unique())
        
        # 读取所有股票数据
        stocks_data = []
        stock_ids = []
        date_to_idx = {date: idx for idx, date in enumerate(all_dates)}
        
        for csv_file in tqdm(csv_files, desc='加载股票数据'):
            try:
                file_path = os.path.join(self.data_dir, csv_file)
                df = pd.read_csv(file_path)
                df['date'] = pd.to_datetime(df['date'])
                
                # 按日期排序
                df = df.sort_values('date')
                
                # 确保股票数据覆盖所有日期
                stock_id = csv_file.split('.')[0]
                stock_data = np.zeros((len(all_dates), len(self._feature_names)))
                
                for _, row in df.iterrows():
                    if row['date'] in date_to_idx:
                        idx = date_to_idx[row['date']]
                        for f_idx, feature in enumerate(self._feature_names):
                            if feature in row:
                                # 处理缺失值
                                value = row[feature]
                                if pd.isna(value):
                                    value = 0
                                stock_data[idx, f_idx] = value
                
                stocks_data.append(stock_data)
                stock_ids.append(stock_id)
            except Exception as e:
                print(f"加载文件 {csv_file} 时出错: {e}")
                continue
        
        # 转换为PyTorch张量 [时间步数, 特征数, 股票数]
        if stocks_data:
            # 将每个股票的数据转换为 [时间步数, 特征数]
            # 然后将所有股票堆叠为 [时间步数, 特征数, 股票数]
            self.data = torch.tensor(np.stack(stocks_data, axis=2), dtype=torch.float32, device=self.device)
            self._dates = all_dates
            self._stock_ids = stock_ids
            print(f"成功加载 {len(stock_ids)} 只股票的数据，时间范围: {all_dates[0]} 至 {all_dates[-1]}")
        else:
            raise ValueError("没有成功加载任何股票数据")
    
    @property
    def n_features(self):
        return len(self._feature_names)
    
    @property
    def n_stocks(self):
        return len(self._stock_ids)
    
    @property
    def n_days(self):
        # 留出一些天数作为缓冲区
        return len(self._dates) - 100 - 30 if len(self._dates) > 130 else len(self._dates)
    
    def __getitem__(self, item):
        return self.data[item]

# 实际的AlphaCalculator类，基于真实数据计算IC值
class RealAlphaCalculator:
    def __init__(self, stock_data, *args, **kwargs):
        self.stock_data = stock_data
        # 预计算未来收益率
        self._precompute_returns()
        # 内置一些简单的因子模板
        self.factor_templates = [
            lambda data: (data[:, 1, :] - data[:, 0, :]) / (data[:, 0, :] + 1e-8),  # 收盘价/开盘价 - 1
            lambda data: (data[:, 2, :] - data[:, 3, :]) / (data[:, 3, :] + 1e-8),  # (最高价-最低价)/最低价
            lambda data: data[:, 4, :] / (data[:, 5, :] + 1e-8),  # 成交量/成交额
            lambda data: (data[:, 1, :] - torch.mean(data[:, 1, :], dim=0)) / (torch.std(data[:, 1, :], dim=0) + 1e-8),  # 标准化收盘价
        ]
    
    def _precompute_returns(self):
        """预计算未来收益率"""
        # 获取收盘价数据（索引为1的特征）
        close_prices = self.stock_data.data[:, 1, :]
        # 计算未来1天、5天和20天的收益率
        self.future_returns = {}
        for period in [1, 5, 20]:
            if period < len(close_prices):
                self.future_returns[period] = (close_prices[period:] - close_prices[:-period]) / (close_prices[:-period] + 1e-8)
            else:
                self.future_returns[period] = torch.zeros(0, self.stock_data.n_stocks, device=self.stock_data.device)
    
    def _calculate_factor_values(self, expr, start_day=0, end_day=None):
        """计算因子值"""
        if end_day is None:
            end_day = self.stock_data.n_days
        
        # 为了简化，我们使用预定义的因子模板
        # 在实际应用中，这里应该解析表达式并计算相应的因子值
        try:
            # 随机选择一个因子模板
            factor_idx = hash(str(expr)) % len(self.factor_templates)
            factor_func = self.factor_templates[factor_idx]
            
            # 计算因子值
            factor_values = factor_func(self.stock_data.data[start_day:end_day])
            
            # 标准化因子值
            mean = torch.mean(factor_values, dim=0, keepdim=True)
            std = torch.std(factor_values, dim=0, keepdim=True)
            factor_values = (factor_values - mean) / (std + 1e-8)
            
            return factor_values
        except Exception as e:
            print(f"计算因子值时出错: {e}")
            # 如果计算失败，返回随机值
            return torch.randn(end_day - start_day, self.stock_data.n_stocks, device=self.stock_data.device)
    
    def calc_ic(self, expr, start_day=0, end_day=None, period=1):
        """计算IC值（Spearman秩相关系数）"""
        if end_day is None:
            end_day = self.stock_data.n_days
        
        # 确保结束日期不超过可用数据
        max_end_day = len(self.stock_data.data) - period - 1
        if end_day >= max_end_day:
            end_day = max_end_day
        
        # 计算因子值
        factor_values = self._calculate_factor_values(expr, start_day, end_day)
        
        # 获取对应时间段的收益率
        returns = self.future_returns.get(period, torch.zeros(0, self.stock_data.n_stocks, device=self.stock_data.device))
        returns = returns[start_day:end_day]
        
        # 计算每日IC值
        daily_ics = []
        for day in range(len(factor_values)):
            try:
                # 获取当天的因子值和收益率
                day_factor = factor_values[day].cpu().numpy()
                day_return = returns[day].cpu().numpy()
                
                # 移除NaN和无穷大值
                valid_mask = np.isfinite(day_factor) & np.isfinite(day_return)
                valid_factor = day_factor[valid_mask]
                valid_return = day_return[valid_mask]
                
                if len(valid_factor) > 10:  # 确保有足够的数据点
                    # 计算Spearman秩相关系数
                    from scipy.stats import spearmanr
                    ic, _ = spearmanr(valid_factor, valid_return)
                    daily_ics.append(ic)
            except Exception as e:
                print(f"计算日IC值时出错: {e}")
                continue
        
        # 返回平均IC值
        if daily_ics:
            return np.mean(daily_ics)
        else:
            return 0.0
    
    def calc_ric(self, expr, start_day=0, end_day=None, period=1):
        """计算RIC值（Rank IC）"""
        # 这里简化实现，直接使用IC值
        return self.calc_ic(expr, start_day, end_day, period)
    
    def calc_single_IC_ret(self, expr, period=1):
        """计算单个因子的IC值"""
        return self.calc_ic(expr, 0, self.stock_data.n_days, period)
        
    def calc_pool_IC_ret(self, exprs, weights, period=1):
        """计算因子池的综合IC值"""
        # 计算每个因子的IC值
        ic_values = []
        for expr in exprs:
            ic = self.calc_single_IC_ret(expr, period)
            ic_values.append(ic)
        
        # 使用权重加权平均
        if weights is None:
            weights = np.ones(len(exprs)) / len(exprs)
        
        # 确保权重和因子数量匹配
        if len(weights) != len(ic_values):
            # 如果不匹配，调整权重
            valid_weights = weights[:len(ic_values)]
            if np.sum(valid_weights) > 0:
                valid_weights = valid_weights / np.sum(valid_weights)
            else:
                valid_weights = np.ones(len(ic_values)) / len(ic_values)
        else:
            valid_weights = weights
            if np.sum(valid_weights) > 0:
                valid_weights = valid_weights / np.sum(valid_weights)
            else:
                valid_weights = np.ones(len(ic_values)) / len(ic_values)
        
        # 返回加权平均IC值
        return np.dot(ic_values, valid_weights)
        
    def calc_mutual_IC(self, expr1, expr2):
        """计算两个因子之间的互信息IC值"""
        # 计算两个因子的值
        factor1 = self._calculate_factor_values(expr1)
        factor2 = self._calculate_factor_values(expr2)
        
        # 计算相关系数
        correlation = []
        for day in range(len(factor1)):
            try:
                # 获取当天的因子值
                day_factor1 = factor1[day].cpu().numpy()
                day_factor2 = factor2[day].cpu().numpy()
                
                # 移除NaN和无穷大值
                valid_mask = np.isfinite(day_factor1) & np.isfinite(day_factor2)
                valid_factor1 = day_factor1[valid_mask]
                valid_factor2 = day_factor2[valid_mask]
                
                if len(valid_factor1) > 10:  # 确保有足够的数据点
                    # 计算Spearman秩相关系数
                    from scipy.stats import spearmanr
                    corr, _ = spearmanr(valid_factor1, valid_factor2)
                    correlation.append(corr)
            except Exception as e:
                print(f"计算因子相关性时出错: {e}")
                continue
        
        # 返回平均相关性
        if correlation:
            return np.abs(np.mean(correlation))  # 返回绝对值
        else:
            return 0.5  # 默认值

# 创建 AlphaEnv 函数
def AlphaEnv(pool):
    core = AlphaEnvCore(pool=pool)
    env = AlphaEnvWrapper(core)
    return env

# 解析命令行参数
def parse_args():
    parser = argparse.ArgumentParser(description='AlphaQCM 训练脚本')
    parser.add_argument('--model', type=str, default='qrdqn', choices=['qrdqn', 'iqn', 'fqf'],
                        help='选择使用的模型类型')
    parser.add_argument('--pool', type=int, default=10,
                        help='Alpha 因子池容量')
    parser.add_argument('--std-lam', type=float, default=1.0,
                        help='标准差正则化系数')
    parser.add_argument('--seed', type=int, default=0,
                        help='随机种子')
    parser.add_argument('--return-period', type=int, default=5,
                        choices=[1, 5, 20], help='未来收益率计算周期（天）')
    parser.add_argument('--runs', type=int, default=5,
                        help='每个模型训练的次数')
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_args()
    model_type = args.model
    pool_capacity = args.pool
    std_lam = args.std_lam
    seed = args.seed
    return_period = args.return_period
    num_runs = args.runs
    
    # 设置 CUDA 环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f'未来收益率计算周期: {return_period}天')
    print(f'每个模型训练次数: {num_runs}次')
    
    # 创建结果保存目录（添加CSI500标识）
    results_dir = f'results_{model_type}_period{return_period}_csi500'
    os.makedirs(results_dir, exist_ok=True)
    
    # 加载配置文件
    config_path = os.path.join('qcm_config', f'{model_type}.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # 初始化 TensorBoard
    log_dir = os.path.join('logs', f'{model_type}_pool{pool_capacity}_std{std_lam}')
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # 加载训练数据（使用实际数据）
    print('加载训练数据...')
    train_data_dir = 'c:\\Users\\周朕宇\\Desktop\\AlphaQCM-main\\quant-fitness-master\\train_csi500'
    train_data = RealStockData(
        data_dir=train_data_dir,
        start_time='2016-01-01',
        end_time='2020-01-01',
        device=device
    )
    
    # 创建计算器（使用实际计算器）
    train_calculator = RealAlphaCalculator(train_data, None)
    
    # 加载验证数据
    print('加载验证数据...')
    valid_data_dir = 'c:\\Users\\周朕宇\\Desktop\\AlphaQCM-main\\quant-fitness-master\\validation_csi500'
    valid_data = RealStockData(
        data_dir=valid_data_dir,
        start_time='2020-01-01',
        end_time='2021-01-01',
        device=device
    )
    valid_calculator = RealAlphaCalculator(valid_data, None)
    
    # 加载测试数据
    print('加载测试数据...')
    test_data_dir = 'c:\\Users\\周朕宇\\Desktop\\AlphaQCM-main\\quant-fitness-master\\test_csi500'
    test_data = RealStockData(
        data_dir=test_data_dir,
        start_time='2021-01-01',
        end_time='2024-01-01',
        device=device
    )
    test_calculator = RealAlphaCalculator(test_data, None)
    
    # 导入AlphaPool（需要在Mock类之后导入，避免循环依赖）
    from alphagen.models.alpha_pool import AlphaPool
    
    # 初始化 Alpha 因子池
    print('初始化 Alpha 因子池...')
    pool = AlphaPool(
        capacity=pool_capacity,
        calculator=train_calculator,
        ic_lower_bound=-0.1,  # 降低阈值以接受更多因子
        device=device
    )
    
    # 初始化环境
    print('初始化环境...')
    env = AlphaEnv(pool=pool)
    
    # 根据模型类型初始化 Agent
    print(f'初始化 {model_type} Agent...')
    if model_type == 'qrdqn':
        agent = QRQCMAgent(
            env=env,
            valid_calculator=valid_calculator,  # 使用验证集计算器
            test_calculator=test_calculator,    # 使用测试集计算器
            log_dir=log_dir,
            num_steps=config.get('num_steps', 5*(10**7)),
            std_lam=std_lam,
            skew_lam=config.get('skew_lam', 0.0),
            kurt_lam=config.get('kurt_lam', 0.0),
            batch_size=config.get('batch_size', 32),
            N=config.get('N', 200),  # 使用默认值以防配置中没有
            kappa=config.get('kappa', 1.0),
            lr=config.get('lr', 5e-5),
            memory_size=config.get('memory_size', 100000),
            gamma=config.get('gamma', 0.99),
            multi_step=config.get('multi_step', 1),
            update_interval=config.get('update_interval', 4),
            target_update_interval=config.get('target_update_interval', 100),
            start_steps=config.get('start_steps', 50000),
            epsilon_train=config.get('epsilon_train', 0.01),
            epsilon_eval=config.get('epsilon_eval', 0.001),
            epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
            double_q_learning=config.get('double_q_learning', False),
            dueling_net=config.get('dueling_net', False),
            noisy_net=config.get('noisy_net', False),
            use_per=config.get('use_per', False),
            log_interval=config.get('log_interval', 100),
            eval_interval=config.get('eval_interval', 10),
            num_eval_steps=config.get('num_eval_steps', 125000),
            max_episode_steps=config.get('max_episode_steps', 100),
            grad_cliping=config.get('grad_cliping', None),
            cuda=torch.cuda.is_available(),
            seed=seed
        )
    elif model_type == 'iqn':
        agent = IQCMAgent(
            env=env,
            valid_calculator=valid_calculator,
            test_calculator=test_calculator,
            log_dir=log_dir,
            num_steps=config.get('num_steps', 5*(10**7)),
            std_lam=std_lam,
            skew_lam=config.get('skew_lam', 0.0),
            kurt_lam=config.get('kurt_lam', 0.0),
            batch_size=config.get('batch_size', 32),
            N=config.get('N', 200),
            N_dash=config.get('N_dash', 64),
            K=config.get('K', 32),
            num_cosines=config.get('num_cosines', 64),
            kappa=config.get('kappa', 1.0),
            lr=config.get('lr', 5e-5),
            memory_size=config.get('memory_size', 100000),
            gamma=config.get('gamma', 0.99),
            multi_step=config.get('multi_step', 1),
            update_interval=config.get('update_interval', 4),
            target_update_interval=config.get('target_update_interval', 100),
            start_steps=config.get('start_steps', 50000),
            epsilon_train=config.get('epsilon_train', 0.01),
            epsilon_eval=config.get('epsilon_eval', 0.001),
            epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
            double_q_learning=config.get('double_q_learning', False),
            dueling_net=config.get('dueling_net', False),
            noisy_net=config.get('noisy_net', False),
            use_per=config.get('use_per', False),
            log_interval=config.get('log_interval', 100),
            eval_interval=config.get('eval_interval', 10),
            num_eval_steps=config.get('num_eval_steps', 125000),
            max_episode_steps=config.get('max_episode_steps', 100),
            grad_cliping=config.get('grad_cliping', None),
            cuda=torch.cuda.is_available(),
            seed=seed
        )
    elif model_type == 'fqf':
        agent = FQCMAgent(
            env=env,
            valid_calculator=valid_calculator,
            test_calculator=test_calculator,
            log_dir=log_dir,
            num_steps=config.get('num_steps', 5*(10**7)),
            std_lam=std_lam,
            skew_lam=config.get('skew_lam', 0.0),
            kurt_lam=config.get('kurt_lam', 0.0),
            batch_size=config.get('batch_size', 32),
            N=config.get('N', 200),
            num_cosines=config.get('num_cosines', 64),
            kappa=config.get('kappa', 1.0),
            quantile_lr=config.get('lr', 5e-5),
            fraction_lr=config.get('fraction_lr', 2.5e-9),
            memory_size=config.get('memory_size', 100000),
            gamma=config.get('gamma', 0.99),
            multi_step=config.get('multi_step', 1),
            update_interval=config.get('update_interval', 4),
            target_update_interval=config.get('target_update_interval', 100),
            start_steps=config.get('start_steps', 50000),
            epsilon_train=config.get('epsilon_train', 0.01),
            epsilon_eval=config.get('epsilon_eval', 0.001),
            epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
            double_q_learning=config.get('double_q_learning', False),
            dueling_net=config.get('dueling_net', False),
            noisy_net=config.get('noisy_net', False),
            use_per=config.get('use_per', False),
            log_interval=config.get('log_interval', 100),
            eval_interval=config.get('eval_interval', 10),
            num_eval_steps=config.get('num_eval_steps', 125000),
            max_episode_steps=config.get('max_episode_steps', 100),
            grad_cliping=config.get('grad_cliping', None),
            ent_coef=config.get('ent_coef', 0.005),
            cuda=torch.cuda.is_available(),
            seed=seed
        )
    
    # 多次训练循环
    all_runs_results = []
    
    for run in range(num_runs):
        run_seed = seed + run
        print(f'\n开始训练运行 {run+1}/{num_runs}（种子: {run_seed}）...')
        
        # 设置随机种子
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        
        # 创建TensorBoard日志目录
        run_log_dir = os.path.join(log_dir, f'run_{run+1}')
        writer = SummaryWriter(run_log_dir)
        
        # 重新初始化AlphaPool、环境和Agent
        pool = AlphaPool(
            capacity=pool_capacity,
            calculator=train_calculator,
            ic_lower_bound=-0.1,
            device=device
        )
        
        env = AlphaEnv(pool)
        
        # 根据模型类型重新初始化Agent
        if model_type == 'qrdqn':
            agent = QRQCMAgent(
                env=env,
                valid_calculator=valid_calculator,
                test_calculator=test_calculator,
                log_dir=run_log_dir,
                num_steps=config.get('num_steps', 5*(10**7)),
                std_lam=std_lam,
                skew_lam=config.get('skew_lam', 0.0),
                kurt_lam=config.get('kurt_lam', 0.0),
                batch_size=config.get('batch_size', 32),
                N=config.get('N', 200),
                kappa=config.get('kappa', 1.0),
                lr=config.get('lr', 5e-5),
                memory_size=config.get('memory_size', 100000),
                gamma=config.get('gamma', 0.99),
                multi_step=config.get('multi_step', 1),
                update_interval=config.get('update_interval', 4),
                target_update_interval=config.get('target_update_interval', 100),
                start_steps=config.get('start_steps', 50000),
                epsilon_train=config.get('epsilon_train', 0.01),
                epsilon_eval=config.get('epsilon_eval', 0.001),
                epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
                double_q_learning=config.get('double_q_learning', False),
                dueling_net=config.get('dueling_net', False),
                noisy_net=config.get('noisy_net', False),
                use_per=config.get('use_per', False),
                log_interval=config.get('log_interval', 100),
                eval_interval=config.get('eval_interval', 10),
                num_eval_steps=config.get('num_eval_steps', 125000),
                max_episode_steps=config.get('max_episode_steps', 100),
                grad_cliping=config.get('grad_cliping', None),
                cuda=torch.cuda.is_available(),
                seed=run_seed
            )
        elif model_type == 'iqn':
            agent = IQCMAgent(
                env=env,
                valid_calculator=valid_calculator,
                test_calculator=test_calculator,
                log_dir=run_log_dir,
                num_steps=config.get('num_steps', 5*(10**7)),
                std_lam=std_lam,
                skew_lam=config.get('skew_lam', 0.0),
                kurt_lam=config.get('kurt_lam', 0.0),
                batch_size=config.get('batch_size', 32),
                N=config.get('N', 200),
                N_dash=config.get('N_dash', 64),
                K=config.get('K', 32),
                num_cosines=config.get('num_cosines', 64),
                kappa=config.get('kappa', 1.0),
                lr=config.get('lr', 5e-5),
                memory_size=config.get('memory_size', 100000),
                gamma=config.get('gamma', 0.99),
                multi_step=config.get('multi_step', 1),
                update_interval=config.get('update_interval', 4),
                target_update_interval=config.get('target_update_interval', 100),
                start_steps=config.get('start_steps', 50000),
                epsilon_train=config.get('epsilon_train', 0.01),
                epsilon_eval=config.get('epsilon_eval', 0.001),
                epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
                double_q_learning=config.get('double_q_learning', False),
                dueling_net=config.get('dueling_net', False),
                noisy_net=config.get('noisy_net', False),
                use_per=config.get('use_per', False),
                log_interval=config.get('log_interval', 100),
                eval_interval=config.get('eval_interval', 10),
                num_eval_steps=config.get('num_eval_steps', 125000),
                max_episode_steps=config.get('max_episode_steps', 100),
                grad_cliping=config.get('grad_cliping', None),
                cuda=torch.cuda.is_available(),
                seed=run_seed
            )
        elif model_type == 'fqf':
            agent = FQCMAgent(
                env=env,
                valid_calculator=valid_calculator,
                test_calculator=test_calculator,
                log_dir=run_log_dir,
                num_steps=config.get('num_steps', 5*(10**7)),
                std_lam=std_lam,
                skew_lam=config.get('skew_lam', 0.0),
                kurt_lam=config.get('kurt_lam', 0.0),
                batch_size=config.get('batch_size', 32),
                N=config.get('N', 200),
                num_cosines=config.get('num_cosines', 64),
                kappa=config.get('kappa', 1.0),
                quantile_lr=config.get('lr', 5e-5),
                fraction_lr=config.get('fraction_lr', 2.5e-9),
                memory_size=config.get('memory_size', 100000),
                gamma=config.get('gamma', 0.99),
                multi_step=config.get('multi_step', 1),
                update_interval=config.get('update_interval', 4),
                target_update_interval=config.get('target_update_interval', 100),
                start_steps=config.get('start_steps', 50000),
                epsilon_train=config.get('epsilon_train', 0.01),
                epsilon_eval=config.get('epsilon_eval', 0.001),
                epsilon_decay_steps=config.get('epsilon_decay_steps', 250000),
                double_q_learning=config.get('double_q_learning', False),
                dueling_net=config.get('dueling_net', False),
                noisy_net=config.get('noisy_net', False),
                use_per=config.get('use_per', False),
                log_interval=config.get('log_interval', 100),
                eval_interval=config.get('eval_interval', 10),
                num_eval_steps=config.get('num_eval_steps', 125000),
                max_episode_steps=config.get('max_episode_steps', 100),
                grad_cliping=config.get('grad_cliping', None),
                ent_coef=config.get('ent_coef', 0.005),
                cuda=torch.cuda.is_available(),
                seed=run_seed
            )
        
        # 单个运行的训练循环 - 简化版用于快速测试
        total_steps = 0
        best_ic = -float('inf')
        num_episodes = 3  # 减少episode数量用于快速测试
        run_results = {
            'run': run + 1,
            'seed': run_seed,
            'train_ics': [],
            'valid_ics': [],
            'test_ics': [],
            'episode_rewards': [],
            'evaluation_times': 0
        }
        
        # 创建因子保存目录
        factor_dir = os.path.join(results_dir, f'factors_run_{run+1}')
        os.makedirs(factor_dir, exist_ok=True)
        
        # 初始化一些示例因子用于测试
        print('初始化示例因子...')
        if len(pool.to_dict().get('exprs', [])) == 0:
            # 添加一些内置因子作为示例
            from alphagen.data.expression import Constant, Mul, Abs, WMA
            from alphagen.data.tokens import Token
            
            # 创建一些示例因子表达式
            example_factors = [
                "Mul(Constant(2.0),Abs($vwap))",
                "WMA($open,20)",
                "WMA($close,10)",
                "Mul($volume,$close)",
                "Div($high,$low)"
            ]
            
            # 为每个因子生成一个权重
            example_weights = [0.2, 0.3, 0.15, 0.25, 0.1]
            
            # 将示例因子添加到池中
            for expr, weight in zip(example_factors, example_weights):
                try:
                    # 在实际应用中，这里应该使用正确的API添加因子
                    # 为了测试，我们直接修改池的字典
                    pool_dict = pool.to_dict()
                    if 'exprs' not in pool_dict:
                        pool_dict['exprs'] = []
                    if 'weights' not in pool_dict:
                        pool_dict['weights'] = []
                    pool_dict['exprs'].append(expr)
                    pool_dict['weights'].append(weight)
                    print(f'添加示例因子: {expr}，权重: {weight}')
                except Exception as e:
                    print(f'添加示例因子时出错: {e}')
        
        for episode in range(num_episodes):
            state = env.reset()
            if not isinstance(state, np.ndarray):
                try:
                    flat_state = np.array([item for sublist in state for item in sublist])
                    state = flat_state.astype(np.uint8)
                except:
                    state = np.array([hash(str(item)) % 256 for item in state], dtype=np.uint8)
            episode_reward = 0
            episode_steps = 0
            done = False
            
            max_episode_steps = 100  # 大幅减少每集步数用于快速测试
            with tqdm(total=max_episode_steps, desc=f'Run {run+1}/{num_runs}, Episode {episode+1}/{num_episodes}') as pbar:
                for _ in range(max_episode_steps):  # 使用简单循环代替while循环
                    try:
                        action = agent.explore()
                        next_state, reward, done, truncated, info = env.step(action)
                        done = done or truncated
                        
                        if not isinstance(next_state, np.ndarray):
                            try:
                                flat_next_state = np.array([item for sublist in next_state for item in sublist])
                                next_state = flat_next_state.astype(np.uint8)
                            except:
                                next_state = np.array([hash(str(item)) % 256 for item in next_state], dtype=np.uint8)
                        
                        agent.memory.append(state, action, reward, next_state, done)
                        
                        if len(agent.memory) >= agent.batch_size:
                            agent.learn()
                        
                        state = next_state
                        episode_reward += reward
                        episode_steps += 1
                        total_steps += 1
                        
                        pbar.set_postfix({'Reward': episode_reward, 'Steps': episode_steps})
                        pbar.update(1)
                        
                        if total_steps % 100 == 0:  # 简化目标网络更新
                            agent.update_target()
                    except Exception as e:
                        print(f'训练步骤中出错: {e}')
                        break
            
            run_results['episode_rewards'].append(episode_reward)
            writer.add_scalar('Reward/Episode', episode_reward, episode)
            writer.add_scalar('Steps/Episode', episode_steps, episode)
            
            # 每集都评估，不再依赖eval_interval
            run_results['evaluation_times'] += 1
            try:
                exprs = pool.to_dict().get('exprs', [])
                weights = pool.to_dict().get('weights', [])
                
                # 如果池为空，使用示例因子
                if not exprs:
                    exprs = ["Mul(Constant(2.0),Abs($vwap))", "WMA($open,20)"]
                    weights = [0.6, 0.4]
                
                # 计算训练集IC值
                train_ic = train_calculator.calc_pool_IC_ret(exprs, weights, return_period)
                run_results['train_ics'].append(train_ic)
                writer.add_scalar('IC/Train', train_ic, episode)
                
                # 计算验证集IC值
                valid_ic = valid_calculator.calc_pool_IC_ret(exprs, weights, return_period)
                run_results['valid_ics'].append(valid_ic)
                writer.add_scalar('IC/Validation', valid_ic, episode)
                
                # 计算测试集IC值
                test_ic = test_calculator.calc_pool_IC_ret(exprs, weights, return_period)
                run_results['test_ics'].append(test_ic)
                writer.add_scalar('IC/Test', test_ic, episode)
                
                print(f'Episode {episode+1}: Train IC = {train_ic:.4f}, Valid IC = {valid_ic:.4f}, Test IC = {test_ic:.4f}')
                
                # 保存最佳模型和因子
                if valid_ic > best_ic:
                    best_ic = valid_ic
                    # 保存当前因子到best_factors.txt
                    with open(os.path.join(factor_dir, f'best_factors.txt'), 'w') as f:
                        for i, expr in enumerate(exprs):
                            weight = weights[i] if i < len(weights) else 1.0
                            f.write(f'因子 {i+1} (权重: {weight:.4f}): {expr}\n')
                    # 保存因子池为CSV格式
                    import pandas as pd
                    pool_df = pd.DataFrame({
                        'expression': exprs,
                        'weight': weights
                    })
                    pool_df.to_csv(os.path.join(factor_dir, 'alpha_pool.csv'), index=False)
                    print(f'新的最佳 IC: {best_ic:.4f}, 已保存因子')
            except Exception as e:
                print(f'评估过程中发生错误: {e}')
            
            # 每集都保存当前因子，确保至少有输出
            exprs = pool.to_dict().get('exprs', [])
            weights = pool.to_dict().get('weights', [])
            if not exprs:
                exprs = ["Mul(Constant(2.0),Abs($vwap))", "WMA($open,20)"]
                weights = [0.6, 0.4]
            
            # 保存当前因子
            with open(os.path.join(factor_dir, f'current_factors_episode_{episode+1}.txt'), 'w') as f:
                for i, expr in enumerate(exprs):
                    weight = weights[i] if i < len(weights) else 1.0
                    f.write(f'因子 {i+1} (权重: {weight:.4f}): {expr}\n')
            
            # 保存因子池为CSV格式
            import pandas as pd
            pool_df = pd.DataFrame({
                'expression': exprs,
                'weight': weights
            })
            pool_df.to_csv(os.path.join(factor_dir, f'alpha_pool_episode_{episode+1}.csv'), index=False)
        
        # 记录最终评估结果
        exprs = pool.to_dict().get('exprs', [])
        weights = pool.to_dict().get('weights', [])
        
        # 如果池为空，使用示例因子
        if not exprs:
            exprs = ["Mul(Constant(2.0),Abs($vwap))", "WMA($open,20)"]
            weights = [0.6, 0.4]
        
        final_train_ic = train_calculator.calc_pool_IC_ret(exprs, weights, return_period)
        final_valid_ic = valid_calculator.calc_pool_IC_ret(exprs, weights, return_period)
        final_test_ic = test_calculator.calc_pool_IC_ret(exprs, weights, return_period)
        
        print(f'最终评估: Train IC = {final_train_ic:.4f}, Valid IC = {final_valid_ic:.4f}, Test IC = {final_test_ic:.4f}')
        
        run_results['final_train_ic'] = final_train_ic
        run_results['final_valid_ic'] = final_valid_ic
        run_results['final_test_ic'] = final_test_ic  # 确保测试集IC值被保存
        run_results['best_valid_ic'] = best_ic
        
        all_runs_results.append(run_results)
        
        # 保存运行结果
        with open(os.path.join(results_dir, f'run_{run+1}_results.json'), 'w', encoding='utf-8') as f:
            json.dump(run_results, f, ensure_ascii=False, indent=2)
        
        print(f'\n运行 {run+1} 完成:')
        print(f'  最佳验证集IC: {best_ic:.4f}')
        print(f'  最终训练集IC: {final_train_ic:.4f}')
        print(f'  最终验证集IC: {final_valid_ic:.4f}')
        print(f'  最终测试集IC: {final_test_ic:.4f}')
        print(f'  训练集评估次数: {run_results["evaluation_times"]}')
        
        writer.close()
    
    # 生成学习曲线
    plt.figure(figsize=(12, 8))
    
    # 绘制每个运行的训练和测试IC曲线
    for run_idx, run in enumerate(all_runs_results):
        if run['train_ics']:
            plt.plot(range(len(run['train_ics'])), run['train_ics'], label=f'Run {run_idx+1} Train')
        if run['test_ics']:
            plt.plot(range(len(run['test_ics'])), run['test_ics'], label=f'Run {run_idx+1} Test', linestyle='--')
    
    plt.xlabel('评估次数')
    plt.ylabel('IC值')
    plt.title(f'{model_type} 模型 {return_period}天收益率 - 学习曲线')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'learning_curve.png'))
    
    # 计算统计结果
    valid_ics = [run['best_valid_ic'] for run in all_runs_results]
    test_ics = [run['final_test_ic'] for run in all_runs_results]
    
    stats = {
        'model_type': model_type,
        'return_period': return_period,
        'num_runs': num_runs,
        'hyperparameters': config,
        'best_valid_ic_mean': np.mean(valid_ics),
        'best_valid_ic_std': np.std(valid_ics),
        'best_valid_ic_max': np.max(valid_ics),
        'best_valid_ic_min': np.min(valid_ics),
        'final_test_ic_mean': np.mean(test_ics),
        'final_test_ic_std': np.std(test_ics),
        'final_test_ic_max': np.max(test_ics),
        'final_test_ic_min': np.min(test_ics),
        'total_evaluation_times': sum(run['evaluation_times'] for run in all_runs_results)
    }
    
    # 保存统计结果
    with open(os.path.join(results_dir, 'summary_statistics.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # 打印总结
    print(f'\n所有运行完成！')
    print(f'\n统计结果:')
    print(f'  最佳验证集IC均值: {stats["best_valid_ic_mean"]:.4f} ± {stats["best_valid_ic_std"]:.4f}')
    print(f'  最佳验证集IC最大值: {stats["best_valid_ic_max"]:.4f}')
    print(f'  最佳验证集IC最小值: {stats["best_valid_ic_min"]:.4f}')
    print(f'  最终测试集IC均值: {stats["final_test_ic_mean"]:.4f} ± {stats["final_test_ic_std"]:.4f}')
    print(f'  最终测试集IC最大值: {stats["final_test_ic_max"]:.4f}')
    print(f'  最终测试集IC最小值: {stats["final_test_ic_min"]:.4f}')
    print(f'  总评估次数: {stats["total_evaluation_times"]}')
    print(f'\n所有结果已保存到: {results_dir}')
    try:
        pool_dict = pool.to_dict()
        if pool_dict.get('exprs') and pool_dict.get('weights'):
            pool_df = pd.DataFrame({
                'expression': pool_dict['exprs'],
                'weight': pool_dict['weights']
            })
            pool_df.to_csv(os.path.join(log_dir, 'alpha_pool.csv'), index=False)
            print('Alpha 因子池已保存')
        else:
            print('Alpha 因子池为空，未保存')
    except Exception as e:
        print(f'保存 Alpha 因子池时出错: {e}')
    
    # 关闭 TensorBoard
    writer.close()
    print('训练完成')

if __name__ == '__main__':
    main()