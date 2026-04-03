from PIL import Image

import numpy as np
 
workspace_mask = np.array(Image.open('./workspace_mask.png'))
print(workspace_mask)
