SELECT COUNT(*) FROM posts as p, postLinks as pl, postHistory as ph WHERE p.Id = pl.PostId AND pl.PostId = ph.PostId AND ph.CreationDate>='2012-07-06 09:26:29'::timestamp;
