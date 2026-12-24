SELECT COUNT(*) FROM posts as p, postLinks as pl, postHistory as ph WHERE p.Id = pl.PostId AND pl.PostId = ph.PostId AND ph.CreationDate>='2014-08-11 04:49:47'::timestamp;
