Save your ontology mappings in `datasets/<dataset_name>/lists/master_labels_<source_dataset>.csv`.
Each dataset must have a mapping between the class name and an id stored in `labels.csv` 
and a mapping between the dataset labels and the master labels stored in `master_labels_<source_dataset>.csv`.
Your source dataset is the one you want to map other taxonomies onto.



### Example: Mapping CamVid to Cityscapes

Here's an example for mapping the [CamVid](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) dataset onto [Cityscapes](https://www.cityscapes-dataset.com/):

First create `datasets/camvid/lists/labels.csv` with the classes (column B) and corresponding ids (column C):

![labels.csv](../figures/labels.png)

Column A and D are unimportant and just there for legacy reasons.
The other columns can be left empty.
Keep in mind that some datasets like ApolloScape or Rellis3D skip some ids.

Now, let's map the CamVid labels to Cityscapes labels.
For this you need to create a file `datasets/camvid/lists/master_labels_cityscapes.csv`:
![labels.csv](../figures/master_labels.png)

Column B contains the master labels for Cityscapes.
From here on, you can map the CamVid classes onto Cityscapes classes.
If a Cityscapes class does not appear in the CamVid dataset, just leave the line next to the class name empty.
This will avoid any false positives of this class when you pseudo-label the CamVid dataset.
If a CanVid class corresponds to multiple Cityscapes classes, you just write the class name in multiple lines.
This is how we determine partial labels for pseudo-labeling.

Finally, make sure that the spelling matches exactly when doing the mapping.
To be on the safe side, just copy and paste the class names from `labels.csv` to `master_labels_cityscapes.csv`.

You also have to create a `labels.csv` and `master_labels_cityscapes.csv` for Cityscapes.
If you want to use the exact Cityscapes labels, you can just map them 1 to 1 onto the master labels.
If you want to use a subset of labels (e.g. the validation subset), you can map the unused labels to void.

The expected file structure is as follows:
```datasets
datasets
    ├── camvid
    │   ├── lists
    │   │   ├── labels.csv
    │   │   └── master_labels_cityscapes.csv
    │   └── ...
    │       
    └── cityscapes
        ├── lists
        │   ├── labels.csv
        │   └── master_labels_cityscapes.csv
        └── ...
``` 

