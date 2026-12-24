SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=0 AND p.Score>=3 AND u.CreationDate<='2011-05-16 06:43:07'::timestamp;
