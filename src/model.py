import torch
from torch import nn

from lib.models import (
    fusion_models,
    table_models,
)
from lib.models.image_models import (
    resnet,
    resnet2p1d,
    pre_act_resnet,
    wide_resnet,
    resnext,
    vit_3d,
)


def get_module_name(name):
    name = name.split(".")
    if name[0] == "module":
        i = 1
    else:
        i = 0
    if name[i] == "features":
        i += 1

    return name[i]


def get_fine_tuning_parameters(model, ft_begin_module):
    if not ft_begin_module:
        return model.parameters()

    parameters = []
    add_flag = False
    for k, v in model.named_parameters():
        if ft_begin_module == get_module_name(k):
            add_flag = True

        if add_flag:
            parameters.append({"params": v})

    return parameters


def create_image_model(opt, i=0):
    assert opt.image_model[i] in [
        "resnet",
        "resnet2p1d",
        "preresnet",
        "wideresnet",
        "resnext",
        "vit",
        "none",
    ]

    if opt.image_model[i] == "resnet":
        image_model = resnet.generate_model(
            model_depth=opt.model_depth[i],
            n_classes=opt.n_classes,
            n_input_channels=opt.n_input_channels[i],
            latent_space=opt.image_latent_dim[i],
            dropout_prob=opt.dropout_prob_image[i],
            shortcut_type=opt.resnet_shortcut[i],
            conv1_t_size=opt.conv1_t_size[i],
            conv1_t_stride=opt.conv1_t_stride[i],
            no_max_pool=opt.no_max_pool[i],
            widen_factor=opt.resnet_widen_factor[i],
        )
    elif opt.image_model[i] == "resnet2p1d":
        image_model = resnet2p1d.generate_model(
            model_depth=opt.model_depth[i],
            n_classes=opt.n_classes,
            n_input_channels=opt.n_input_channels[i],
            latent_space=opt.image_latent_dim[i],
            shortcut_type=opt.resnet_shortcut[i],
            conv1_t_size=opt.conv1_t_size[i],
            conv1_t_stride=opt.conv1_t_stride[i],
            no_max_pool=opt.no_max_pool[i],
            widen_factor=opt.resnet_widen_factor[i],
        )
    elif opt.image_model[i] == "wideresnet":
        image_model = wide_resnet.generate_model(
            model_depth=opt.model_depth[i],
            k=opt.wide_resnet_k[i],
            latent_space=opt.image_latent_dim[i],
            n_classes=opt.n_classes,
            n_input_channels=opt.n_input_channels[i],
            shortcut_type=opt.resnet_shortcut[i],
            conv1_t_size=opt.conv1_t_size[i],
            conv1_t_stride=opt.conv1_t_stride[i],
            no_max_pool=opt.no_max_pool[i],
        )
    elif opt.image_model[i] == "resnext":
        image_model = resnext.generate_model(
            model_depth=opt.model_depth[i],
            cardinality=opt.resnext_cardinality[i],
            latent_space=opt.image_latent_dim[i],
            dropout_prob=opt.dropout_prob_image[i],
            n_classes=opt.n_classes,
            n_input_channels=opt.n_input_channels[i],
            shortcut_type=opt.resnet_shortcut[i],
            conv1_t_size=opt.conv1_t_size[i],
            conv1_t_stride=opt.conv1_t_stride[i],
            no_max_pool=opt.no_max_pool[i],
        )
    elif opt.image_model[i] == "preresnet":
        image_model = pre_act_resnet.generate_model(
            model_depth=opt.model_depth[i],
            n_classes=opt.n_classes,
            n_input_channels=opt.n_input_channels[i],
            latent_space=opt.image_latent_dim[i],
            shortcut_type=opt.resnet_shortcut[i],
            conv1_t_size=opt.conv1_t_size[i],
            conv1_t_stride=opt.conv1_t_stride[i],
            no_max_pool=opt.no_max_pool[i],
        )
    elif opt.image_model[i] == "vit":
        image_model = vit_3d.generate_model(
            model_depth=opt.model_depth[i],
            sample_size=opt.sample_size,
            latent_space=opt.image_latent_dim[i],
            dropout_prob=opt.dropout_prob_image[i],
            n_classes=opt.n_classes,
        )
    else:
        image_model = None

    return image_model


def create_table_model(opt, i):
    assert opt.table_model[i] in ["mlp", "none"]

    if opt.table_model[i] == "mlp":
        table_model = table_models.mlp(
            opt.n_covariates[i],
            latent_space=opt.table_latent_dim[i],
            n_hidden_layers=opt.n_hidden_layers[i],
            dropout_prob=opt.dropout_prob_table[i],
            n_classes=opt.n_classes,
        )
    else:
        table_model = None

    return table_model


def generate_model(opt):
    if opt.n_image_models == 0:
        image_models = None
    elif opt.n_image_models >= 1:
        image_models = [create_image_model(opt, i) for i in range(opt.n_image_models)]

    if opt.n_table_models == 0:
        table_models = None
    elif opt.n_table_models >= 1:
        table_models = [create_table_model(opt, i) for i in range(opt.n_table_models)]

    submodels = []
    if image_models is not None:
        submodels += image_models
    if table_models is not None:
        submodels += table_models

    if len(submodels) > 1:
        if opt.fusion_type == "mlp":
            model = fusion_models.fusion_mlp(
                submodels,
                num_fusion_layers=opt.n_fusion_layers,
                fusion_dim=opt.fusion_dim,
                dropout_prob=opt.dropout_prob_fusion,
                n_classes=opt.n_classes,
                freeze_submodels=True,
                resize_latent_space=opt.resize_latent_space,
            )
        else:
            model = fusion_models.fusion_transformer(
                submodels,
                num_fusion_layers=opt.n_fusion_layers,
                fusion_type=opt.fusion_type,
                heads=opt.heads,
                fusion_dim=opt.fusion_dim,
                dropout_prob=opt.dropout_prob_fusion,
                n_classes=opt.n_classes,
                freeze_submodels=True,
                resize_latent_space=opt.resize_latent_space,
            )
    elif len(submodels) == 1:
        model = submodels[0]
    else:
        model = None

    return model


def load_pretrained_model(model, pretrain_path, n_finetune_classes):
    if pretrain_path:
        print("loading pretrained model {}".format(pretrain_path))
        pretrain = torch.load(pretrain_path, map_location="cpu")

        model.load_state_dict(pretrain["state_dict"])
        tmp_model = model
        tmp_model.classifier = nn.Linear(
            tmp_model.classifier.in_features, n_finetune_classes
        )

    return model


def load_submodels(model, submodel_paths):
    if submodel_paths:
        for i, path in enumerate(submodel_paths):
            print("loading submodel {}".format(path))
            model.load_submodel(i, path)

    return model


def make_data_parallel(model, is_distributed, device):
    if is_distributed:
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
            model.to(device)

            model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
        else:
            model.to(device)
            model = nn.parallel.DistributedDataParallel(model)
    elif device.type == "cuda":
        model = nn.DataParallel(model, device_ids=None).cuda()

    return model
