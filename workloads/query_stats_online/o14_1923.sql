SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=0 AND u.CreationDate<='2013-08-15 10:38:12'::timestamp;
