SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=0 AND u.CreationDate<='2012-10-06 21:51:10'::timestamp;
