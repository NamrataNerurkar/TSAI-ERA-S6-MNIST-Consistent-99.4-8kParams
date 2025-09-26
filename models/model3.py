'''
Objective
1. Add more params & make the layers better 
- Added some big channels with transition in the end layers
- Max Pooling at RF = 5 > RF = 7? Test
- Don't pool too soon (post 2-3 layers) or too late (close too output)
- As a heuristic, after pooling layers, double the channels 

4. Add augmentation to improve training & resultant gaps in test-train accuracy: rotation, we guess that 5-7 degrees should be sufficient. But test what works best
5. Add LR Scheduler for better training efficiency
6. Dropout from previous layer may be interfering with training accuracy. Try iterations & find the optimal dropout 

Results
- Number of Params: 7992
- Best Training: 99.27%
- Best Test: 99.42%

Analysis
- Training is happening properly now ie augmentation successful & lowering dropout rate also helped!
- Train & test accuracies both increased due to better architecture, max pooling placed in the right layers, more channels in end layers etc 
- LR Scheduler helps converge faster 


'''

import torch.nn as nn
import torch.nn.functional as F

dropout_value = 0.0

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.convblock1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )


        self.convblock2 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=8, kernel_size=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )


    # POOL

        self.convblock3 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            # nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )



        self.convblock4 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )


        self.convblock5 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )



        self.convblock6 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=8, kernel_size=(1, 1), padding=0, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )


        self.convblock7 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(dropout_value)
        )

        self.convblock8 = nn.Sequential(
                    nn.Conv2d(in_channels=16, out_channels=10, kernel_size=(1, 1), padding=0, bias=False), # 7x7 output should become 1 number for each channel - ie probability of each channel; so we need 7x7 kernel
                    # nn.BatchNorm2d(10), NEVER - dont transform; we need the final probability output
                    # nn.ReLU() NEVER! - dont transform; we need the final probability output
                    # nn.Dropout(dropout_value)

        )

        self.pool2 = nn.MaxPool2d(2, 2) # output_size = 11
        self.pool1 = nn.MaxPool2d(2, 2) # output_size = 11
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.convblock1(x) # 28x28 → 26x26 | RF = 3
        x = self.convblock2(x) # 26x26 → 24x24 | RF = 5
        x = self.pool1(x)      # 24x24 → 12x12 | RF = 10

        x = self.convblock3(x) # 12x12 → 12x12 (1x1 conv) | RF = 10
        x = self.convblock4(x) # 12x12 → 10x10 (3x3 conv) | RF = 14
        x = self.convblock5(x) # 10x10 → 8x8  (3x3 conv) | RF = 18
        # x = self.pool2(x)

        x = self.convblock6(x) # 4x4 → 4x4   (1x1 conv)  | RF = 36
        x = self.convblock7(x) # 4x4 → 2x2   (3x3 conv)  | RF = 44

        x = self.gap(x)        # 2x2 → 1x1   (GAP)       | RF = Full image (28x28)
        x = self.convblock8(x) # 1x1 → 1x1   (1x1 conv)  | RF = Full image
        x = x.view(-1, 10)
        return F.log_softmax(x, dim=-1)