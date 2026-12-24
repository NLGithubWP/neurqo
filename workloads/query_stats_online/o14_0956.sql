SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND u.CreationDate<='2011-07-11 23:47:10'::timestamp;
