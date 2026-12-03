import unittest
from medical.topn import validate_config,should_enter,add_entry,checkpoint_name

class TopNTests(unittest.TestCase):
    def test_boundary_and_ties(self):
        self.assertFalse(should_enter(.838999,[],6,83.9))
        self.assertTrue(should_enter(.839,[],6,83.9))
        board=[dict(rank_dice=.84,epoch=1),dict(rank_dice=.83,epoch=2)]
        self.assertFalse(should_enter(.83,board,2,0))
        self.assertTrue(should_enter(.830001,board,2,0))
        self.assertFalse(should_enter(float('nan'),[],2,0))
        for enabled,size,threshold in [(2,5,0),(1,0,0),(1,5,101),(1,5,float('nan'))]:
            with self.assertRaises(ValueError):validate_config(enabled,size,threshold)

    def test_300_epochs(self):
        board=[];history=[]
        for epoch in range(1,301):
            score=.839 if epoch<=7 else .839+((epoch*37)%101)/100000
            if should_enter(score,board,7,83.9):
                e=dict(epoch=epoch,rank_dice=score,full_dice=1-score)
                history.append(e);board,evicted=add_entry(board,e,7)
                self.assertLessEqual(len(evicted),1)
        self.assertEqual(len(board),7)
        self.assertGreater(len(history),7)
        self.assertEqual(board,sorted(history,key=lambda e:(-e['rank_dice'],e['epoch']))[:7])

    def test_names(self):
        self.assertEqual(checkpoint_name(247,.847916,12.4443),'epoch_247_dice_84.7916_hd95_12.4443.pth')
        self.assertEqual(checkpoint_name(1,0,None),'epoch_001_dice_0.0000_hd95_NA.pth')
        with self.assertRaises(ValueError):checkpoint_name(1,.8,float('nan'))

if __name__=='__main__':unittest.main()
