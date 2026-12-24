SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2010-09-18 18:40:17'::timestamp AND p.PostTypeId=1 AND u.Views>=454;
