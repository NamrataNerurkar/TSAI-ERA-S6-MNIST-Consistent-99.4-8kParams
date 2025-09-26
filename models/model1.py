'''
### Objective
- Get the set-up right
Set Transforms
Set Data Loader
Set Basic Working Code
Set Basic Training  & Test Loop
- Get the basic skeleton right
- Have a lighter model by tweaking channels

### Results
- No of Params: 13026
- Best Train Accuarcy: 99.03
- Best Test Accuracy: 98.66

### Analysis
- Basics are in place
- Overfit - big gap b/w train & test accuracy. Heuristics: out of 0.97, 0.5 can be passed to test and it still won't reach 99.4% test accuracy
- Learning is slow - starts at 21% accuracy & shoots up; can optimise that
- Params not meeting the less than 8k criteria. We are at ~13k

'''

import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module): # Model 1 Arch

    def __init__(self): # Structure of NN
        super().__init__() # Inheritance from nn.Module

        # Input Block
        self.convblock1 = nn.Sequential( # in sequential, you define a block that is executed in sequence
            nn.Conv2d(in_channels=1, out_channels=10, kernel_size=(3, 3), padding=0, bias=False),
            nn.ReLU()
            ) # output_size = 26

        # CONVOLUTION BLOCK 1
        self.convblock2 = nn.Sequential(
            nn.Conv2d(in_channels=10, out_channels=10, kernel_size=(3, 3), padding=0, bias=False), # channels best at 2^x
            nn.ReLU()
            ) # output_size = 24

        self.convblock3 = nn.Sequential(
            nn.Conv2d(in_channels=10, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            nn.ReLU()
        ) # output_size = 22

        # TRANSITION BLOCK 1 - not right before output
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # output_size = 11
        self.convblock4 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=10, kernel_size=(1, 1), padding=0, bias=False), # can use 3x3 but we aim to reduce channels so 1x1
            nn.ReLU()
        ) # output_size = 11 # no loss here because 1x1

        # CONVOLUTION BLOCK 2
        self.convblock5 = nn.Sequential(
            nn.Conv2d(in_channels=10, out_channels=10, kernel_size=(3, 3), padding=0, bias=False),
            nn.ReLU()
        ) # output_size = 9

        self.convblock6 = nn.Sequential(
            nn.Conv2d(in_channels=10, out_channels=16, kernel_size=(3, 3), padding=0, bias=False),
            nn.ReLU()
        ) # output_size = 7

        # OUTPUT BLOCK
        self.convblock7 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(1, 1), padding=0, bias=False),
            nn.ReLU()
        ) # output_size = 7

        self.convblock8 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=10, kernel_size=(7, 7), padding=0, bias=False), # 7x7 output should become 1 number for each channel - ie probability of each channel; so we need 7x7 kernel
            # nn.BatchNorm2d(10), NEVER - dont transform; we need the final probability output
            # nn.ReLU() NEVER! - dont transform; we need the final probability output

        ) # output_size = 1

    def forward(self, x):
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.pool1(x)
        x = self.convblock4(x)
        x = self.convblock5(x)
        x = self.convblock6(x)
        x = self.convblock7(x)
        x = self.convblock8(x)
        x = x.view(-1, 10)
        return F.log_softmax(x, dim=-1) # to get numbers into % values for the probability feel