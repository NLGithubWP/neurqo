SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND u.CreationDate<='2010-11-23 06:27:37'::timestamp;
