import argparse
from pathlib import Path


def convert_arg_line_to_args(arg_line):
    for arg in arg_line.split():
        if not arg.strip():
            continue
        if arg[0] == "#":
            break
        yield arg


def parse_opts():
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.convert_arg_line_to_args = convert_arg_line_to_args
    parser.add_argument(
        "--root_path", default=None, type=Path, help="Root directory path"
    )
    parser.add_argument(
        "--image_path", default=None, type=Path, help="Directory path of images"
    )
    parser.add_argument(
        "--annotation_path", default=None, type=Path, help="Annotation file path"
    )
    parser.add_argument(
        "--table_path",
        default=None,
        nargs="+",
        type=Path,
        help="Clinical covariate table file path",
    )
    parser.add_argument(
        "--result_path", default=None, type=Path, help="Result directory path"
    )
    parser.add_argument("--dataset", default="kinetics", type=str, help="Used dataset")
    parser.add_argument(
        "--input_type",
        default=None,
        nargs="+",
        type=str,
        help="(gray | graynmask | csv",
    )
    parser.add_argument(
        "--block_input",
        default=[],
        nargs="+",
        type=int,
        help="Use mean for some input types to block them",
    )
    parser.add_argument("--n_classes", default=400, type=int, help="Number of classes")
    parser.add_argument(
        "--n_covariates",
        default=[99],
        nargs="+",
        type=int,
        help="Number of clinical covariates",
    )
    parser.add_argument(
        "--n_pretrain_classes",
        default=0,
        type=int,
        help=(
            "Number of classes of pretraining task."
            "When using --pretrain_path, this must be set."
        ),
    )
    parser.add_argument(
        "--pretrain_path", default=None, type=Path, help="Pretrained model path (.pth)."
    )
    parser.add_argument(
        "--ft_begin_module",
        default="",
        type=str,
        help=(
            "Module name of beginning of fine-tuning"
            "(conv1, layer1, fc, denseblock1, classifier, ...)."
            "The default means all layers are fine-tuned."
        ),
    )
    parser.add_argument(
        "--sample_size", default=96, type=int, help="Height and width of inputs"
    )
    parser.add_argument(
        "--sample_duration", default=16, type=int, help="Temporal duration of inputs"
    )
    parser.add_argument(
        "--sample_t_stride",
        default=1,
        type=int,
        help="If larger than 1, input frames are subsampled with the stride.",
    )
    parser.add_argument(
        "--padding",
        action="store_true",
        help="If true padding is performed, else resize to sample_size.",
    )
    parser.add_argument(
        "--hflip", action="store_true", help="If true holizontal flipping is performed."
    )
    parser.add_argument(
        "--rotate", action="store_true", help="If true, 90 rotation is performed."
    )
    parser.add_argument(
        "--colorjitter", action="store_true", help="If true colorjitter is performed."
    )
    parser.add_argument(
        "--mixup",
        default=0.0,
        type=float,
        help="The ratio of mixup augmented samples during training (0~1)",
    )
    parser.add_argument(
        "--balanced_sampling",
        action="store_true",
        help="If true positive and negative samples are sampled equally during training.",
    )
    parser.add_argument(
        "--learning_rate",
        default=0.1,
        type=float,
        help=("Initial learning rate" "(divided by 10 while training by lr scheduler)"),
    )
    parser.add_argument("--momentum", default=0.9, type=float, help="Momentum")
    parser.add_argument("--dampening", default=0.0, type=float, help="dampening of SGD")
    parser.add_argument("--weight_decay", default=1e-3, type=float, help="Weight Decay")
    parser.add_argument(
        "--dataset_stats",
        default="hcm_hv_LGE_v4",
        type=str,
        help=("dataset for mean values of mean subtraction" "(hcm_hv_LGE_v4)"),
    )
    parser.add_argument(
        "--normalize_table_data",
        default=False,
        type=bool,
        help=("If true, table data are normalized by mean and standard deviation."),
    )
    parser.add_argument("--dim", default=1, type=int, help=("channels of dataset"))
    parser.add_argument(
        "--no_mean_norm",
        action="store_true",
        help="If true, inputs are not normalized by mean.",
    )
    parser.add_argument(
        "--no_std_norm",
        action="store_true",
        help="If true, inputs are not normalized by standard deviation.",
    )
    parser.add_argument(
        "--value_scale",
        default=1,
        type=int,
        help="If 1, range of inputs is [0-1]. If 255, range of inputs is [0-255].",
    )
    parser.add_argument("--nesterov", action="store_true", help="Nesterov momentum")
    parser.add_argument(
        "--loss",
        default="crossentropy",
        type=str,
        help="Loss functions (crossentropy | focal)",
    )
    parser.add_argument(
        "--focal_gamma", default=2, type=float, help="Gamma of focal loss"
    )
    parser.add_argument(
        "--optimizer", default="sgd", type=str, help="Optimizers (sgd | rmsprop | adam)"
    )
    parser.add_argument(
        "--lr_scheduler",
        default="multistep",
        type=str,
        help="Type of LR scheduler (multistep | plateau | cosine)",
    )
    parser.add_argument(
        "--multistep_milestones",
        default=[50, 100, 150],
        type=int,
        nargs="+",
        help="Milestones of LR scheduler. See documentation of MultistepLR.",
    )
    parser.add_argument(
        "--overwrite_milestones",
        action="store_true",
        help="If true, overwriting multistep_milestones when resuming training.",
    )
    parser.add_argument(
        "--plateau_patience",
        default=10,
        type=int,
        help="Patience of LR scheduler. See documentation of ReduceLROnPlateau.",
    )
    parser.add_argument(
        "--T_0",
        default=40,
        type=int,
        help="Number of iterations for the first restart of LR scheduler. See documentation of CosineAnnealingWarmRestarts.",
    )
    parser.add_argument(
        "--T_multi",
        default=1,
        type=int,
        help="Increase factor for T of LR scheduler. See documentation of CosineAnnealingWarmRestarts.",
    )
    parser.add_argument("--batch_size", default=128, type=int, help="Batch Size")
    parser.add_argument(
        "--inference_batch_size",
        default=0,
        type=int,
        help="Batch Size for inference. 0 means this is the same as batch_size.",
    )
    parser.add_argument(
        "--batchnorm_sync",
        action="store_true",
        help="If true, SyncBatchNorm is used instead of BatchNorm.",
    )
    parser.add_argument(
        "--n_epochs", default=200, type=int, help="Number of total epochs to run"
    )
    parser.add_argument(
        "--early_stop",
        action="store_true",
        help="If true, early stop when loss does not decrease.",
    )
    parser.add_argument(
        "--early_stop_patience", default=10, type=int, help="Patience of early stop."
    )
    parser.add_argument(
        "--n_val_samples",
        default=1,
        type=int,
        help="Number of validation samples for each activity",
    )
    parser.add_argument(
        "--resume_path",
        default=None,
        type=Path,
        help="Save data (.pth) of previous training",
    )
    parser.add_argument(
        "--fresh_optim",
        action="store_true",
        help="If true, training is performed from epoch 0.",
    )
    parser.add_argument(
        "--submodels_path",
        default=None,
        nargs="+",
        type=str,
        help="Save data (.pth) of previous trained submodels",
    )
    parser.add_argument(
        "--no_train", action="store_true", help="If true, training is not performed."
    )
    parser.add_argument(
        "--no_val", action="store_true", help="If true, validation is not performed."
    )
    parser.add_argument(
        "--test", action="store_true", help="If true, test is performed."
    )
    parser.add_argument(
        "--inference", action="store_true", help="If true, inference is performed."
    )
    parser.add_argument(
        "--inference_subset",
        default="test",
        type=str,
        help="Used subset in inference (train | val | test)",
    )
    parser.add_argument(
        "--inference_stride",
        default=16,
        type=int,
        help="Stride of sliding window in inference.",
    )
    parser.add_argument(
        "--inference_no_average",
        action="store_true",
        help="If true, outputs for segments in a video are not averaged.",
    )
    parser.add_argument(
        "--no_cuda", action="store_true", help="If true, cuda is not used."
    )
    parser.add_argument(
        "--n_threads",
        default=4,
        type=int,
        help="Number of threads for multi-thread loading",
    )
    parser.add_argument(
        "--checkpoint",
        default=10,
        type=int,
        help="Trained model is saved at every this epochs.",
    )
    parser.add_argument(
        "--save_submodels",
        default=True,
        type=bool,
        help="Save submodels in fusion model checkpoint.",
    )
    parser.add_argument(
        "--n_image_models", default=1, type=int, help="Number of image models"
    )
    parser.add_argument(
        "--image_model",
        default="none",
        nargs="+",
        type=str,
        help="(none | resnet | resnet2p1d | preresnet | wideresnet | resnext | densenet | mvit | swin",
    )
    parser.add_argument(
        "--image_latent_dim",
        default=[8],
        nargs="+",
        type=int,
        help="Dimension of latent space of image model",
    )
    parser.add_argument(
        "--dropout_prob_image",
        default=[0],
        nargs="+",
        type=float,
        help="Dropout probability for image model",
    )
    # for resnet
    parser.add_argument(
        "--model_depth",
        default=[18],
        nargs="+",
        type=int,
        help="Depth of resnet (10 | 18 | 34 | 50 | 101)",
    )
    parser.add_argument(
        "--conv1_t_size",
        default=[7],
        nargs="+",
        type=int,
        help="Kernel size in t dim of conv1.",
    )
    parser.add_argument(
        "--conv1_t_stride",
        default=[1],
        nargs="+",
        type=int,
        help="Stride in t dim of conv1.",
    )
    parser.add_argument(
        "--no_max_pool",
        default=[False],
        nargs="+",
        type=bool,
        help="If true, the max pooling after conv1 is removed.",
    )
    parser.add_argument(
        "--resnet_shortcut",
        default=["B"],
        nargs="+",
        type=str,
        help="Shortcut type of resnet (A | B)",
    )
    parser.add_argument(
        "--resnet_widen_factor",
        default=[1.0],
        nargs="+",
        type=float,
        help="The number of feature maps of resnet is multiplied by this value",
    )
    parser.add_argument(
        "--wide_resnet_k", default=[2], nargs="+", type=int, help="Wide resnet k"
    )
    parser.add_argument(
        "--resnext_cardinality",
        default=[8],
        nargs="+",
        type=int,
        help="ResNeXt cardinality",
    )
    # for table models
    parser.add_argument(
        "--n_table_models", default=1, type=int, help="Number of table models"
    )
    parser.add_argument(
        "--table_model",
        default="none",
        nargs="+",
        type=str,
        help="(none | mlp | transformer",
    )
    parser.add_argument(
        "--table_latent_dim",
        default=[8],
        nargs="+",
        type=int,
        help="Dimension of latent space of table model",
    )
    parser.add_argument(
        "--dropout_prob_table",
        default=[0],
        nargs="+",
        type=float,
        help="Dropout probability for table model",
    )
    parser.add_argument(
        "--n_hidden_layers",
        default=[0],
        nargs="+",
        type=int,
        help="Number of hidden layers in table model",
    )
    # for fusion model
    parser.add_argument(
        "--n_fusion_layers", default=1, type=int, help="Number of fusion layers"
    )
    parser.add_argument(
        "--fusion_type",
        default="self",
        type=str,
        help="Type of fusion (self | cross | bottleneck)",
    )
    parser.add_argument(
        "--heads",
        default=8,
        type=int,
        help="Number of heads in fusion transformer layer",
    )
    parser.add_argument(
        "--fusion_dim",
        default=8,
        type=int,
        help="Dimension of fusion bottleneck (for fusion_transformer) or mlp latent space (for fusion_mlp)",
    )
    parser.add_argument(
        "--dropout_prob_fusion",
        default=0,
        type=float,
        help="Dropout probability for fusion",
    )
    parser.add_argument(
        "--resize_latent_space",
        default=None,
        nargs="+",
        type=int,
        help="Dimension of latent space of each submodel",
    )

    parser.add_argument(
        "--manual_seed", default=1, type=int, help="Manually set random seed"
    )
    parser.add_argument(
        "--accimage",
        action="store_true",
        help="If true, accimage is used to load images.",
    )
    parser.add_argument(
        "--output_topk",
        default=5,
        type=int,
        help="Top-k scores are saved in json file.",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="If true, output tensorboard log file.",
    )
    parser.add_argument(
        "--write_embeddings", action="store_true", help="If true, output embeddings."
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Use multi-processing distributed training to launch "
        "N processes per node, which has N GPUs.",
    )
    parser.add_argument(
        "--dist_url",
        default="tcp://127.0.0.1:23456",
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument(
        "--world_size",
        default=-1,
        type=int,
        help="number of nodes for distributed training",
    )

    args, unkown = parser.parse_known_args()
    print("Unknown arguments: {}".format(unkown))

    return args
