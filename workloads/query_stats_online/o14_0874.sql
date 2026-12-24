SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=0 AND p.Score<=1 AND u.CreationDate<='2012-03-08 11:40:30'::timestamp;
