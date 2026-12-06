"""Online ranking following EMCAD's Synapse candidate selection rules."""
import math
from decimal import Decimal

def validate_config(enabled, size, threshold_percent):
    # 开关与榜单容量是实验记录的一部分。即使关闭榜单也校验输入，
    # 避免无效参数进入 config.json；门槛为百分数，不是0~1的小数。
    if isinstance(enabled,bool) or enabled not in (0,1):
        raise ValueError('TOPN_ENABLED must be 0 or 1')
    if isinstance(size,bool) or not isinstance(size,int) or size<1:
        raise ValueError('TOPN must be a positive integer')
    if not math.isfinite(threshold_percent) or not 0<=threshold_percent<=100:
        raise ValueError('TOPN_DICE_THRESHOLD must be a percentage in [0,100]')

def should_enter(score, board, size, threshold_percent):
    # 先判断绝对门槛，再判断动态榜尾。用未四舍五入的Dice排名；
    # Decimal避免0.839*100的二进制浮点舍入误伤83.9%的等值门槛。
    validate_config(1,size,threshold_percent)
    if not math.isfinite(score) or not 0<=score<=1:return False
    if Decimal(str(score))*100<Decimal(str(threshold_percent)):return False
    return len(board)<size or score>min(e['rank_dice'] for e in board)

def add_entry(board, entry, size):
    # Dice降序，同分较早epoch优先；返回新榜与应删除的旧榜成员。
    ranked=sorted([*board,entry],key=lambda e:(-e['rank_dice'],e['epoch']))
    return ranked[:size],ranked[size:]

def checkpoint_name(epoch, dice, hd95):
    # 文件名的Dice来自本次完整评价（不是用于排名的验证Dice）。
    # HD95沿用当前medical.metrics的网格距离；全部表面距离未定义时
    # 明确写NA而不是伪造0或跳过本轮权重。
    if epoch<1 or dice is None or not math.isfinite(dice) or not 0<=dice<=1:
        raise ValueError('Invalid full evaluation Dice')
    if hd95 is not None and (not math.isfinite(hd95) or hd95<0):
        raise ValueError('Invalid full evaluation HD95')
    distance='NA' if hd95 is None else f'{hd95:.4f}'
    return f'epoch_{epoch:03d}_dice_{dice*100:.4f}_hd95_{distance}.pth'


SYNAPSE_ORGANS = (('Aorta','aorta'), ('GB','gallbladder'), ('KL','left kidney'), ('KR','right kidney'), ('Liver','liver'), ('PC','pancreas'), ('SP','spleen'), ('SM','stomach'))

def evaluated_checkpoint_name(epoch, result, prefix='epoch', smoke=False):
    """Use the same evaluated weights and unrounded metrics as the existing report."""
    if not smoke and len(result['by_case']) != 12:
        raise ValueError('Expected all 12 Synapse test cases before naming checkpoint')
    name = checkpoint_name(epoch, result['dice'], result['hd95'])[:-4]
    if prefix != 'epoch':
        name = prefix + '_' + name
    fields = []
    for short, organ in SYNAPSE_ORGANS:
        value = result['by_organ'][organ]['dice']
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Invalid Dice for ' + organ)
        fields.append(short + ('NA' if value is None else f'{value*100:.2f}'))
    return name + '_' + '_'.join(fields) + '.pth'
