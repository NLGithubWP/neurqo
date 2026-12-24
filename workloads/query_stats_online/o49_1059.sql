SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=6 AND u.CreationDate>='2014-01-06 08:52:26'::timestamp;
