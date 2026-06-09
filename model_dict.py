from model import Transolver_Irregular_Mesh

def get_model(args):
    model_dict = {
        'Transolver_Irregular_Mesh': Transolver_Irregular_Mesh, # for PDEs in 1D space or in unstructured meshes
    }
    return model_dict[args.model]
