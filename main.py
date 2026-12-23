import json
import argparse
from trainer import train
import ssl
import certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())



def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args)  # Converting argparse Namespace to a dict.
    args.update(param)  # Add parameters from json
    for key in ("data_root", "out_dir", "smoke_epochs"):  # optional command-line overrides
        if args.get("cli_" + key) is not None:
            args[key] = args["cli_" + key]
    if args.get("cli_device") is not None:
        args["device"] = [args["cli_device"]]

    train(args)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)

    return param


def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorithms.')
    parser.add_argument('--config', type=str, default='./exps/finetune.json',
                        help='Json file of settings.')
    parser.add_argument('--data-root', dest='cli_data_root', default=None)
    parser.add_argument('--out-dir', dest='cli_out_dir', default=None)
    parser.add_argument('--smoke-epochs', dest='cli_smoke_epochs', type=int, default=None)
    parser.add_argument('--device', dest='cli_device', default=None, help='GPU index, or -1 for CPU')

    return parser


if __name__ == '__main__':
    main()
