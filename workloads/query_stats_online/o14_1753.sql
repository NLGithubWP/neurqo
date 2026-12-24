SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=0 AND u.CreationDate<='2011-08-24 05:39:50'::timestamp;
