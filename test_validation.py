import numpy as np

def run_validation(net, val_loader):
    corrects = np.zeros(val_loader.data_size)
    for b in range(val_loader.batches):
        data, label = val_loader.get_batch()
        res, _ = net.forward_prop(data, False)
        corrects[b * val_loader.batch_size:(b + 1) * val_loader.batch_size] = res.argmax(-1) == label
    val_loader.reset()

    accuracy = corrects.sum() / len(corrects)
    return accuracy

def run_test(net, val_loader, results_file):
    with open(results_file, "w") as f:
        for b in range(val_loader.batches):
            data = val_loader.get_batch()
            res, _ = net.forward_prop(data, False)
            res = res.argmax(1) + 1
            f.writelines(["{}\n".format(res[i]) for i in range(len(res))])
