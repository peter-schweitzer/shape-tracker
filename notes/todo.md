# ToDo

- make offsets just offset

## make offsets just offset

currently all offsets just get added onto the buffer index.
this is effectively the same as having them all added up already as a single offset value.

this will make reshaping a view easier, because the offsets don't have to be _around ge-fucked_ to make sense
