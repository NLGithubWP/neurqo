SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=1 AND u.CreationDate<='2013-10-13 03:18:50'::timestamp;
