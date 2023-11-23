"""
Architecture Source:
https://pytorch-tutorial.readthedocs.io/en/latest/tutorial/chapter03_intermediate/3_2_2_cnn_resnet_cifar10/
"""

import torch.nn as nn

# 3x3 convolution
#It is used before bn layers and has bias = False
def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                     stride=stride, padding=1, bias=False)

# nxn convolution
#It is used before bn layers and has bias = False
def conv_nxn(n, in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=n, 
                     stride=stride, padding=(n-1)//2, bias=False)

# Residual block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out
        
# ResNet
class ResNet(nn.Module):
    def __init__(self, args, block, layers):
        super(ResNet, self).__init__()
        stride = [1, 2, 2]
        self.in_channels = 16
        self.conv = conv_nxn(args["first_conv"], 1, 16) #conv3x3(1, 16)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self.make_layer(block, 16, layers[0], stride[0])
        self.layer2 = self.make_layer(block, 32, layers[1], stride[1]) #2
        self.layer3 = self.make_layer(block, 64, layers[2], stride[2]) #2
        self.avg_pool = nn.AvgPool2d(8)
        
        feature_size = args['win_size']
        for item in stride:
            feature_size /= item
            #print(feature_size)
        
        classification_flat = int(feature_size*feature_size)
        
        if args['task'] == "classification":
            self.fc = nn.Linear(classification_flat, args['class_bins']) #64
        elif args['task'] == "regression":
            self.fc = nn.Linear(classification_flat, 1)

    def make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if (stride != 1) or (self.in_channels != out_channels):
            downsample = nn.Sequential(
                conv3x3(self.in_channels, out_channels, stride=stride),
                nn.BatchNorm2d(out_channels))
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for i in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        #print("Shape 1", x.size())
        out = self.conv(x)
        #print("Shape 2", out.size())
        out = self.bn(out)
        out = self.relu(out)
        out = self.layer1(out)
        #print("Shape 3", out.size())
        out = self.layer2(out)
        #print("Shape 4", out.size())
        out = self.layer3(out)
        #print("Shape 5", out.size())
        out = self.avg_pool(out)
        #print("Shape 6", out.size())
        #out.size(0) maintains the batch size
        #This might be the key why my previous network isn't performing well!!
        out = out.view(out.size(0), -1)
        #print("Shape 7", out.size())
        out = self.fc(out)
        #print("Shape 8", out.size())
        return out