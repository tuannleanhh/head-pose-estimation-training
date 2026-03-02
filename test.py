import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
import utils.util
from parse_config import ConfigParser
from utils import prepare_device


def main(config):
    logger = config.get_logger('test')

    # setup data_loader instances
    data_loader = getattr(module_data, config['data_loader']['type'])(
        config['data_loader']['args']['data_dir'],
        batch_size=16,
        shuffle=False,
        validation_split=0.0,
        training=False,
        num_workers=10
    )

    # prepare for (multi-device) GPU training
    device, device_ids = prepare_device(config['n_gpu'])
    logger.info(f"Current device using: {device}")

    # build model architecture
    model = config.init_obj('arch', module_arch, device=device)
    model = model.to(device)
    # logger.info(model)

    # get function handles of loss and metrics
    # loss_fn = getattr(module_loss, config['loss'])
    metric_fns = [getattr(module_metric, met) for met in config['metrics']]

    logger.info('Loading checkpoint: {} ...'.format(config.resume))
    checkpoint = torch.load(config.resume)
    state_dict = checkpoint['state_dict']
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    # prepare model for testing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    total_metrics = torch.zeros(len(metric_fns))

    yaw_error = .0
    pitch_error = .0
    roll_error = .0
    total_images = 0
    degree_range = torch.Tensor(list(range(-99, 99, 3))).to(device)

    with torch.no_grad():
        for i, (data, binned_labels, continuous_labels) in enumerate(tqdm(data_loader)):
            data = data.to(device)
            binned_labels = binned_labels.to(device)
            continuous_labels = continuous_labels.to(device)
            total_images += continuous_labels.size(0)
            yaw_pred, pitch_pred, roll_pred = model(data, training=False)

            yaw_label = continuous_labels[:, 0].float()
            pitch_label = continuous_labels[:, 1].float()
            roll_label = continuous_labels[:, 2].float()

            yaw_error += torch.sum(torch.abs(yaw_pred - yaw_label)).data
            pitch_error += torch.sum(torch.abs(pitch_pred - pitch_label)).data
            roll_error += torch.sum(torch.abs(roll_pred - roll_label)).data

            #
            # save sample images, or do something with output here
            # print(data.shape)

            #

            # computing loss, metrics on test set
            # loss = loss_fn(output, target)
            # batch_size = data.shape[0]
            # total_loss += loss.item() * batch_size
            # for i, metric in enumerate(metric_fns):
            #     total_metrics[i] += metric(output, target) * batch_size

    mae = (yaw_error + pitch_error + roll_error) / 3 / total_images
    yaw_error /= total_images
    pitch_error /= total_images
    roll_error /= total_images

    print('Error [Yaw: {:.4f}], [Pitch: {:.4f}], [Roll: {:.4f}], MAE: {:.4f}'.format(yaw_error.item(), pitch_error.item(),
                                                                               roll_error.item(), mae))

    n_samples = len(data_loader.sampler)
    log = {'loss': total_loss / n_samples}
    log.update({
        met.__name__: total_metrics[i].item() / n_samples for i, met in enumerate(metric_fns)
    })
    logger.info(log)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default='config.json', type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume',
                      default='/home/tuanla/workspace/head_pose/saved/models/train_7_1_22/0107_115957/checkpoint-epoch58.pth',
                      type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default='1', type=str,
                      help='indices of GPUs to enable (default: all)')

    config = ConfigParser.from_args(args)
    main(config)
